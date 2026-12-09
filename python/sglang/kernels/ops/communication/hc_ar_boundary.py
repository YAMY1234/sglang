"""TP all-reduce folded into the decode HC macro boundary (SGLANG_AF_ARFOLD).

Wraps ``csrc/distributed/hc_ar_boundary.cuh``: one kernel in place of a TP
all-reduce of a ``[rows, 2560]`` BF16 partial (or of the deferred MoE output,
``moe_finalize_shared_gate_all_reduce``'s stage) followed by
``hc_combine_norm_gate``, with the same bits as that pair. It stages through a
CustomAllReduceV2 push plane (the decode-MoE plane of qwen4_decode).
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    get_jit_cuda_arch,
    is_arch_support_pdl,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.kernels.ops.communication.all_reduce import Communicator

logger = logging.getLogger(__name__)

HC_COUNT = 4
HIDDEN = 2560
MAX_ROWS = 16
_TRIGGERS = {"entry": 0, "wait": 1, "reduced": 2}
# When the next kernel may launch: microbench rows 4/8/16 best (or tied) after the reduce.
TRIGGER = _TRIGGERS[os.environ.get("SGLANG_AF_ARFOLD_TRIGGER", "reduced")]
# experts per token of the module the plain fold shares with the MoE fold (set by warmup)
TOP_K = 10


@cache_once
def _jit_module(world_size: int, top_k: int) -> Module:
    if is_hip_runtime() or get_jit_cuda_arch().major < 9:
        raise RuntimeError("the HC all-reduce boundary needs CUDA SM90 or newer clusters")
    args = make_cpp_args(world_size, is_arch_support_pdl(), top_k)
    return load_jit(
        "hc_ar_boundary",
        *args,
        cuda_files=["distributed/all_reduce_fusion.cuh", "distributed/hc_ar_boundary.cuh"],
        cuda_wrappers=[
            ("plain", f"HcArBoundary<{args}>::plain"),
            ("moe_fp32", f"HcArBoundary<{args}>::moe<fp32_t>"),
            ("moe_bf16", f"HcArBoundary<{args}>::moe<bf16_t>"),
        ],
    )


_WARMED: set = set()


def warmup_on_all_ranks(*, group, world_size: int, top_k: int) -> None:
    """Build (or load) the module on every rank of ``group`` and raise on all of
    them if any rank failed: a rank without it would leave its peers polling."""
    global TOP_K
    key = (group.unique_name, world_size, top_k)
    if key in _WARMED:
        return
    TOP_K = top_k
    _WARMED.add(key)
    error = None
    start = time.perf_counter()
    try:
        _jit_module(world_size, top_k)
    except Exception as exc:  # noqa: BLE001 -- reported below, on every rank
        error = exc
    import torch.distributed as dist

    failed = torch.zeros(group.world_size, dtype=torch.int32, device="cpu")
    failed[group.rank_in_group] = int(error is not None)
    dist.all_reduce(failed, group=group.cpu_group)
    if failed.any():
        ranks = failed.nonzero().flatten().tolist()
        raise RuntimeError(
            f"SGLANG_AF_ARFOLD: the HC all-reduce boundary failed to build on rank(s) "
            f"{ranks} of {group.unique_name}"
            + (f": {error!r}" if error is not None else "")
        ) from error
    logger.info(
        "SGLANG_AF_ARFOLD: kernel ready on every rank of %s (world %d, top_k %d, %.1f s)",
        group.unique_name,
        world_size,
        top_k,
        time.perf_counter() - start,
    )


def _outputs(residual: torch.Tensor, gate: bool):
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    partials_out = (
        torch.empty((residual.shape[0], 8, HC_COUNT), device=residual.device, dtype=torch.float32)
        if gate
        else None
    )
    return combined, normalized, partials_out


def hc_ar_combine_norm_gate(
    comm: Communicator,
    top_k: int,
    block_partial: torch.Tensor,
    residual: torch.Tensor,
    partials: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    inject_weight: Optional[torch.Tensor],
    *,
    trigger: int = TRIGGER,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """``hc_combine_norm_gate(all_reduce(block_partial), residual, partials,
    norm_weight, eps, inject_weight)`` in one kernel."""
    combined, normalized, partials_out = _outputs(residual, inject_weight is not None)
    _jit_module(comm.world_size, top_k).plain(
        comm,
        block_partial,
        residual,
        partials,
        norm_weight,
        inject_weight,
        combined,
        normalized,
        partials_out,
        float(eps),
        trigger,
    )
    return combined, normalized, partials_out


def hc_moe_ar_combine_norm_gate(
    comm: Communicator,
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: torch.Tensor,
    shared_gate: torch.Tensor,
    residual: torch.Tensor,
    partials: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    inject_weight: Optional[torch.Tensor],
    *,
    trigger: int = TRIGGER,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """``hc_combine_norm_gate(moe_finalize_shared_gate_all_reduce(...), residual,
    partials, norm_weight, eps, inject_weight)`` in one kernel."""
    combined, normalized, partials_out = _outputs(residual, inject_weight is not None)
    module = _jit_module(comm.world_size, expert_weights.shape[1])
    run = module.moe_fp32 if expert_weights.dtype == torch.float32 else module.moe_bf16
    run(
        comm,
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        shared_output,
        shared_gate,
        residual,
        partials,
        norm_weight,
        inject_weight,
        combined,
        normalized,
        partials_out,
        float(eps),
        trigger,
    )
    return combined, normalized, partials_out
