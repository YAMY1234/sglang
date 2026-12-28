"""Combine of the FlashInfer NVLink one-sided fence all-to-all after a push finalize.

With MSPARK_A2A_PUSH=1 the experts' finalize writes each live row straight into the
combine region of the rank that owns the token, so the combine only waits for every
peer's round flag and sums local rows (``jit/csrc/muse_spark/a2a_push_combine.cuh``).
It replaces ``NVLinkOneSidedAlltoAll.combine`` (prepare-combine + pull combine) on
fence rounds and leaves the instance in the same state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# FlashInfer's timeoutCycles(): seconds times an assumed 2 GHz clock64().
_ASSUMED_CLOCK_HZ = 2_000_000_000


@cache_once
def _jit_module(top_k: int) -> Module:
    args = make_cpp_args(top_k, is_arch_support_pdl())
    return load_jit(
        "muse_spark_a2a_push_combine",
        *args,
        cuda_files=["muse_spark/a2a_push_combine.cuh"],
        cuda_wrappers=[("run", f"MuseSparkA2APushCombine<{args}>::run")],
    )


def push_combine(a2a) -> torch.Tensor:
    """Close the open fence round of `a2a` (an NVLinkOneSidedAlltoAll whose peers'
    finalize pushed this rank's rows into its combine region) and return the
    combined [local tokens, hidden] bf16 output."""
    state, index, meta = a2a._round, a2a._index, a2a.metainfo
    output = torch.empty(
        state["local_num_tokens"],
        a2a.params.hidden_size,
        dtype=torch.bfloat16,
        device=a2a.workspace.device,
    )
    _jit_module(a2a.params.top_k).run(
        a2a.workspace,
        output,
        a2a.ep_rank,
        state["tokens_per_rank"],
        int(meta[index.FLAG_VAL_OFFSET_INDEX]),
        int(meta[index.COMBINE_COMPLETION_FLAGS_OFFSET_INDEX]),
        int(meta[index.TOPK_TARGET_RANKS_OFFSET_INDEX]),
        int(meta[index.TOPK_TARGET_INDICES_OFFSET_INDEX]),
        state["combine_offset"],
        a2a.config.timeout_sec * _ASSUMED_CLOCK_HZ,
    )
    a2a._round = None
    a2a._state["round_owner"] = None
    return output
