"""CUDA JIT wrapper for the Kimi-K3 SM100 attention-residual kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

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
            ],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
        )


@cache_once
def _jit_fused_tma_ext_module(
    chunk_rows: int, occupancy: int, consumer_regs: int
) -> Module:
    """SGLANG_R1210_KDANORM_BANKQ's run_ext in a module of its own, so the served module
    builds none of its kernels. Same knobs and arch as _jit_fused_tma_module."""
    major, minor = torch.cuda.get_device_capability()
    args = make_cpp_args(
        _DIM,
        _MAX_BANK_ROWS,
        chunk_rows,
        occupancy,
        consumer_regs,
    )
    with override_jit_cuda_arch(major, minor, suffix="a"):
        return load_jit(
            _make_name("fused_tma_ext"),
            *args,
            cuda_files=["kimi_k3/attn_res/fused_tma.cuh"],
            cuda_wrappers=[("run_ext", f"AttnResFusedTmaKernel<{args}>::run_ext")],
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


def attn_res_fused_tma_ext(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    addend: Optional[torch.Tensor] = None,
    sum_out: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    mxfp8: bool = False,
    write_prefix: bool = False,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """SGLANG_R1210_KDANORM_BANKQ (default off): attn_res_fused_tma with the pending prefix
    add folded in and / or the output quantized to MXFP8 in the epilogue.

    addend : [T, H] bf16; the true prefix is prefix_sum + addend (the bytes of
             torch's BF16 add), written to sum_out [T, H]; the normed output
             goes to out [T, H]. Requires sum_out and out.
    mxfp8  : also return (q [T, H] float8_e4m3fn, sf [ceil(T / 128) * 128 *
             H / 32] uint8), the bytes of mxfp8_quantize(out,
             is_sf_swizzled_layout=True, alignment=32). Without addend, only
             the MXFP8 output is written (no BF16 out).
    """
    q = sf = None
    if mxfp8:
        tokens = prefix_sum.shape[0]
        q = torch.empty(
            (tokens, _DIM), dtype=torch.float8_e4m3fn, device=prefix_sum.device
        )
        alloc = torch.zeros if tokens % 128 else torch.empty
        sf = alloc(
            ((tokens + 127) // 128 * 128 * (_DIM // 32),),
            dtype=torch.uint8,
            device=prefix_sum.device,
        )
    _jit_fused_tma_ext_module(*_tuning(nvb, prefix_sum.shape[0])).run_ext(
        prefix_sum,
        bank,
        cw,
        ow,
        addend,
        sum_out,
        out,
        None if q is None else q.view(torch.uint8),
        sf,
        nvb,
        eps,
        write_prefix,
    )
    return None if q is None else (q, sf)
