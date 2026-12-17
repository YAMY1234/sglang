"""DEP1 (SGLANG_Q38_DEP1): the Qwen4 MTP draft layer's MoE replicated on every TEP rank (EP1 / TP1), attention unchanged.

At TEP4 the draft MoE holds 128 of 512 FP8 experts and a TP4 shard of the shared expert per rank, so every draft pass
ends in the finalize + shared gate + TP4 push all-reduce (AR2; with LLHC2, hcpf_finalize). Here each rank also holds an
EP1 copy of the block (all 512 experts, the whole shared expert; MKB19 row 4, u_dep1), and the draft's decode MoE calls
of 1..8 rows run on it: the D2a front + DA body at 512 local experts, then the local finalize (+ the HC write-back fold)
of kernels/ops/gemm/hcpf_local.py, with no exchange. The input row is the same on every rank (it follows the attention
TP sum, summed in rank order), so every rank computes the same output and the LM head's TP4 exchange is unchanged.

Keys. Boot: SGLANG_Q38_DEP1=1 builds the copy (TEP layout only: tp 4, attention TP over the whole TP group, no attention
DP / CP / PP, the D6 FP8 draft). Per call (q38_ab key): SGLANG_Q38_DEP1=1 routes the call to the copy, 0 keeps the
served TP4 block, so one boot holds both arms. Weights: the MTP checkpoint's mlp.* tensors are loaded twice (dup_weights).
Numerics: Q2 against TP4 (the routed top-10 sum and the shared expert's K are summed whole instead of as 4 bf16-rounded
rank partials); the draft is served as shipped (same FP8 experts, BF16 shared expert, router, gate).
Engagement: Q38_DEP1_ENGAGED rank=r rows=n path=fold|plain d2a=0|1 (first captured call per tag), HCPF_ENGAGED
site=ffn-dep1, MTPENG1_MOE_ENGAGED ... local=512.
"""
from __future__ import annotations

import contextlib
import logging
import os
import sys

import torch
from torch import nn

from sglang.kernels.ops import q38_engaged as _q38e

logger = logging.getLogger(__name__)

BOOT = os.environ.get("SGLANG_Q38_DEP1", "0") == "1"
MAX_ROWS = 8  # D2a's MAX_ROWS and the HC fold's rows


def on() -> bool:
    return os.environ.get("SGLANG_Q38_DEP1", "0") == "1"


@contextlib.contextmanager
def solo_scope():
    """TP / attention TP / MoE EP and TP narrowed to this rank alone (DRTP1's draft_solo group)."""
    from sglang.srt.distributed.parallel_state import get_draft_solo_group, patch_tensor_parallel_group

    with patch_tensor_parallel_group(get_draft_solo_group(), owns_attention=True):
        yield


def _applies(layer) -> bool:
    from sglang.srt.layers.dp_attention import is_sm103_tep
    from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    return (
        BOOT
        and isinstance(getattr(layer, "mlp", None), Qwen2MoeSparseMoeBlock)
        and layer.mlp._q38_d6
        and layer._decode_moe_comm is not None
        and is_sm103_tep()
        and p.tp_size == 4
        and p.attn_tp_size == p.tp_size
        and p.attn_dp_size == 1
        and p.attn_cp_size == 1
        and p.pp_size == 1
    )


def maybe_build(layer, build_block) -> None:
    """After the layer built its TP4 block: build the EP1 copy as layer.dep1.mlp. `build_block()` constructs the
    block with the layer's own arguments (prefix included, so the quant method is the same); it runs in the solo
    scope, which every rank enters at once (the solo group's creation is collective)."""
    if not _applies(layer):
        if BOOT:
            logger.info("Q38_DEP1 not built for layer %d (not a TEP4 D6 draft MoE)", getattr(layer, "layer_id", -1))
        return
    with solo_scope():
        blk = build_block()
    ex = blk.experts
    assert ex.num_local_experts == ex.num_experts == 512 and ex.moe_ep_rank == 0, (ex.num_local_experts,)
    holder = nn.Module()
    holder.mlp = blk
    layer.dep1 = holder
    logger.info("Q38_DEP1 built: layer %d MoE copy at EP1 (local experts %d, shared expert TP1, alt stream %s)",
                layer.layer_id, ex.num_local_experts, blk.alt_stream is not None)


def dup_weights(weights):
    """The MTP checkpoint's mlp.* tensors again under the copy's name (mtp.layers.0.mlp.* -> mtp.layers.0.dep1.mlp.*)."""
    n = 0
    for name, w in weights:
        yield name, w
        if "mtp" in name and ".mlp." in name and ".dep1." not in name:
            n += 1
            yield name.replace(".mlp.", ".dep1.mlp.", 1), w
    logger.info("Q38_DEP1 weights: %d mlp tensors loaded twice (TP4 block and the EP1 copy)", n)


def wants(layer, hidden: torch.Tensor) -> bool:
    return (
        "dep1" in layer._modules
        and on()
        and 1 <= hidden.shape[0] <= MAX_ROWS
        and hidden.dtype == torch.bfloat16
        and hidden.stride(1) == 1
        and not torch.compiler.is_compiling()
    )


def run(layer, hidden: torch.Tensor) -> torch.Tensor:
    """qwen4_decode_moe on the EP1 copy: the full MoE output row (no all-reduce owed)."""
    from sglang.kernels.ops.gemm import hcpf_local as KL
    from sglang.kernels.ops.moe.shared_expert_gate import shared_expert_gate
    from sglang.srt.layers.moe.moe_runner import q38_mtp_moe
    from sglang.srt.model_executor.runner import get_is_capture_mode

    mlp = layer.dep1.mlp
    rows = hidden.shape[0]
    d2a = q38_mtp_moe.on() and q38_mtp_moe.wants(hidden, mlp)
    with solo_scope():
        if mlp.alt_stream is not None and get_is_capture_mode():
            current = torch.cuda.current_stream()
            mlp.alt_stream.wait_stream(current)
            with torch.cuda.stream(mlp.alt_stream):
                gate = shared_expert_gate(hidden, mlp.shared_expert_gate.weight)
                shared = mlp._forward_shared_experts(hidden, apply_gate=False)
            deferred = q38_mtp_moe.run(hidden, mlp) if d2a else mlp._forward_router_experts(hidden, defer_finalize=True)
            current.wait_stream(mlp.alt_stream)
            gate.record_stream(current)
            shared.record_stream(current)
        else:
            gate = shared_expert_gate(hidden, mlp.shared_expert_gate.weight)
            deferred = q38_mtp_moe.run(hidden, mlp) if d2a else mlp._forward_router_experts(hidden, defer_finalize=True)
            shared = mlp._forward_shared_experts(hidden, apply_gate=False)
    hc = sys.modules.get("sglang.srt.layers.q38_hcpf")
    fold = hc is not None and hc.wants("ffn", rows)
    _q38e.log_captured("Q38_DEP1", (rows, fold, d2a), "rows=%d path=%s d2a=%d local=%d", rows,
                       "fold" if fold else "plain", int(d2a), mlp.experts.num_local_experts)
    if fold:  # LLHC2: the FFN write-back folded into the local finalize
        return hc.finalize_local(deferred.gemm2_out, deferred.expanded_idx_to_permuted_idx, deferred.expert_weights,
                                 shared, gate)
    return KL.finalize(deferred.gemm2_out, deferred.expanded_idx_to_permuted_idx, deferred.expert_weights, shared, gate)


def q38_preflight():
    """ovlpre hook: the local finalize kernels, and the D2a fp8 front at 512 local experts (rows 1 / 4)."""
    from sglang.kernels.ops.gemm import hcpf_local as KL
    from sglang.srt.layers.moe.moe_runner import q38_mtp_moe as M

    KL.q38_preflight()
    for rows in (1, 4):
        assert M._front(rows, M.H, M._default_tile(rows, M.E), M.E) is not None, "DEP1: fp8 front at 512 local"
