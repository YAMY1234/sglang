# SPDX-License-Identifier: Apache-2.0
"""Ergo dense and mixture-of-experts models.

The residual stream stays in fp32 and is rounded to the compute dtype only at
projection inputs, matching the trainer. Parameter names follow the checkpoint.
"""

from __future__ import annotations

import copy
import logging
import os
import re
from typing import Callable, Iterable, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.activation.activation import relu2
from sglang.kernels.ops.activation.relu2_mxfp8 import relu2_mxfp8
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.layernorm.ergo_norm_residual import (
    ergo_moe_out_norm_residual_norm,
    ergo_norm_residual_norm,
)
from sglang.kernels.ops.layernorm.fused_rmsnorm import (
    fused_qk_rmsnorm_from_qkv,
    fused_qk_rmsnorm_rope_kv_from_qkv,
    fused_rmsnorm,
)
from sglang.kernels.ops.moe.ep_moe_kernels import (
    expert_rmsnorm_masked_inplace,
    expert_rmsnorm_weighted_sum,
    expert_rmsnorm_weighted_sum_indexed,
)
from sglang.kernels.ops.communication.ergo_decode_slices import DecodeSlices
from sglang.kernels.ops.moe.ergo import pack_shared_routed
from sglang.kernels.ops.moe.ergo_router_gemv import router_gemv, router_gemv_covered
from sglang.kernels.ops.moe.prims_ts_routes import expert_rmsnorm_permuted_routes
from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.aux_hidden_states import AuxHiddenStates, pack_aux_hidden_states
from sglang.srt.layers.communication.ergo_seq_parallel import (
    MultimemPlane,
    get_multimem_plane,
)
from sglang.srt.layers.dp_attention import (
    get_dp_global_num_tokens,
    get_is_extend_in_batch,
    is_dp_attention_enabled,
    set_is_extend_in_batch,
)
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.moe.ergo_mega_moe import (
    allocate_ergo_mega_moe_buffer,
    check_ergo_mega_moe_parallelism,
    forward_ergo_mega_moe,
    forward_ergo_mega_moe_rows,
    use_ergo_jit_megamoe,
    use_ergo_mega_moe,
)
from sglang.srt.layers.moe.ergo_persistent_experts import (
    ErgoPersistentExpertsWeights,
    ergo_persistent_experts_supported,
    forward_ergo_persistent_experts,
    init_ergo_persistent_experts_runtime,
)
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.host_backed_experts import host_backed_like
from sglang.srt.layers.moe.mega_moe import is_mega_moe_experts_ready
from sglang.srt.layers.moe.token_dispatcher.base import (
    CombineInput,
    DispatchOutput,
    PermutedRoutes,
    RoutewiseLayout,
)
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2CombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config, Mxfp4MoEMethod
from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod,
    precompile_splitk_tactics,
    register_bf16_splitk_tactics,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import RotaryEmbedding, get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.models.ergo_megamoe import (
    ergo_megamoe_token_cap,
    forward_ergo_megamoe,
)
from sglang.srt.runtime_context import get_exec, get_memory, get_parallel, get_spec


def _ergo_static_expert_map(layer_id: int):
    """Physical->logical expert ids of this layer when a static placement is loaded
    (--init-expert-location), else None (f27 behaviour)."""
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

    metadata = get_global_expert_location_metadata()
    if metadata is None:
        return None
    return metadata.physical_to_logical_map_cpu[layer_id].tolist()

logger = logging.getLogger(__name__)

_ROUTER_GEMV = envs.SGLANG_OPT_ERGO_ROUTER_GEMV.get()
# The MoE output norm and the post-FFN norm-blend-norm in one launch (bit-identical).
_FUSE_FFN_OUT_NORMS = envs.SGLANG_OPT_ERGO_FUSE_FFN_OUT_NORMS.get()
# Decode / target verify: each attention TP rank keeps the residual rows of its own
# token slice; see ergo_decode_slices.py. 2: the shared expert's rows are reduced
# on a side stream under MegaMoE.
_DECODE_SLICES = envs.SGLANG_ERGO_DECODE_SLICES.get()
if _DECODE_SLICES not in (0, 1, 2):
    raise ValueError(f"SGLANG_ERGO_DECODE_SLICES={_DECODE_SLICES}: expected 0, 1 or 2")


def _router_logits(
    hidden_states: torch.Tensor, gate_kernel: torch.Tensor
) -> torch.Tensor:
    """fp32 router logits of bf16 [num_tokens, hidden] rows and the bf16 gate:
    bf16 x bf16 products are exact in fp32, so both paths match the trainer's fp32
    routing up to summation order. Small batches take the clustered GEMV
    (SGLANG_OPT_ERGO_ROUTER_GEMV), the rest a bf16 GEMM with fp32 output."""
    if (
        _ROUTER_GEMV
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and gate_kernel.dtype == torch.bfloat16
        and router_gemv_covered(*hidden_states.shape, gate_kernel.shape[0])
    ):
        return router_gemv(hidden_states.contiguous(), gate_kernel)
    return linear_bf16_fp32(hidden_states, gate_kernel)


# SGLANG_OPT_ERGO_VR_GEMM_TABLE: Ergo TP8 dense BF16 GEMMs on VR200 (sm_107), measured
# with cold weights under CUDA-graph replay.
# Exact (m, n, k) -> FlashInfer cluster split-K (mma_m, mma_n, split_k, stages); decode
# rows are 5 x batch (DSpark block 4), and the DSpark draft's qkv shares wqkv's shape.
_VR_SPLITK_CLUSTER = {
    **{
        (m, 1024, 8192): t  # shared-expert up: 6.2 -> 2.6-3.5 us (TGV)
        for m, t in [(5, (64, 8, 8, 10)), (10, (64, 8, 4, 11))]
        + [(m, (64, 16, 4, 10)) for m in (15, 20, 25, 30)]
    },
    **{
        (m, 1280, 8192): t  # wqkv: 4.8-5.1 -> 3.0-3.8 us (cuBLAS)
        for m, t in [(4, (64, 8, 8, 10)), (5, (64, 8, 8, 10)), (8, (64, 8, 8, 10))]
        + [(m, (64, 16, 8, 12)) for m in (10, 12)]
        + [(m, (64, 16, 4, 10)) for m in (15, 16, 20, 24, 25, 28, 30, 32)]
    },
    **{
        (m, 4096, 8192): t  # dense block up: 7.8-9.6 -> 6.3-7.8 us
        for m, t in [(5, (128, 8, 4, 9)), (10, (128, 16, 4, 8))]
        + [(m, (64, 32, 2, 13)) for m in (15, 20, 25, 30)]
    },
}
# Exact (m, n, k) -> FlashInfer warp split-K (output_tile, token_tile, k_tile, stages, loaders).
_VR_SPLITK_WARP = {
    (5, 8192, 4096): (16, 8, 128, 8, 1),  # dense block down: 7.5 -> 6.3 us (TGV)
    (10, 8192, 4096): (16, 16, 128, 6, 1),
}


def _register_vr_gemm_table() -> bool:
    if not (envs.SGLANG_OPT_ERGO_VR_GEMM_TABLE.get() and current_arch().is_sm(10, 7)):
        return False
    register_bf16_splitk_tactics(cluster=_VR_SPLITK_CLUSTER, warp=_VR_SPLITK_WARP)
    return True


# Sequence-parallel extend (see `_SeqShard`); off unless asked for.
_PREFILL_SEQ_PARALLEL = envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL.get()
_MEGA_MOE_SEQ_PARALLEL = envs.SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL.get()
_PREFILL_REPLICATED_SHARED_EXPERT = (
    envs.SGLANG_ERGO_PREFILL_REPLICATED_SHARED_EXPERT.get()
    and (_PREFILL_SEQ_PARALLEL or _MEGA_MOE_SEQ_PARALLEL)
)
_PREFILL_SEQ_PARALLEL_MIN_TOKENS = max(
    1, envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS.get()
)
_prefill_seq_parallel_logged = False
# SGLANG_ERGO_SP_GEMM_COMM: passes of at least MIN_TOKENS overlap the all-gather
# with the column-parallel GEMM and fuse the wo reduce-scatter into its GEMM.
_SP_GEMM_COMM = envs.SGLANG_ERGO_SP_GEMM_COMM.get()
_SP_GEMM_COMM_MIN_TOKENS = envs.SGLANG_ERGO_SP_GEMM_COMM_MIN_TOKENS.get()
# The fused GEMM-RS only for K <= this: at K 8192 (the dense layer-0 down) its
# CUTLASS GEMM is slower than cuBLAS + the exact pull RS (3.59 vs 3.08 ms at 32K rows).
_SP_GEMM_RS_MAX_K = 4096
_sp_gemm_comm_logged = False
# SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS: see `set_dspark_target_hidden_projector`.
_DRAFT_FC_ROWS = envs.SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS.get()
_draft_fc_rows_logged = False
# SGLANG_ERGO_P_DENSE_MXFP8: the dense linears run on MXFP8 weights (E4M3 + UE8M0 per
# 32 along K) quantized once at load; the fused GEMM-RS linears (K <= _SP_GEMM_RS_MAX_K
# under SGLANG_ERGO_SP_GEMM_COMM: wo, sharded shared down) stay BF16. Prefill only.
_P_DENSE_MXFP8 = os.environ.get("SGLANG_ERGO_P_DENSE_MXFP8", "0") == "1"
_MXFP8_BACKEND = os.environ.get("SGLANG_ERGO_P_DENSE_MXFP8_BACKEND", "cutlass")
# SGLANG_ERGO_P_DENSE_MXFP8_SHARED_ONLY: of the dense linears only the shared expert's;
# QKV, O and the dense first-layer FFN keep the checkpoint's BF16 weights.
_P_DENSE_MXFP8_SHARED_ONLY = (
    os.environ.get("SGLANG_ERGO_P_DENSE_MXFP8_SHARED_ONLY", "0") == "1"
)
# SGLANG_ERGO_P_DENSE_MXFP8_FUSED: in sequence-parallel extends the norms and ReLU^2 before
# the MXFP8 wqkv / shared up / shared down write MXFP8 rows themselves, and the MoE output
# norm joins the post-FFN norm-blend-norm (with SGLANG_OPT_ERGO_FUSE_FFN_OUT_NORMS).
_P_DENSE_MXFP8_FUSED = (
    _P_DENSE_MXFP8 and os.environ.get("SGLANG_ERGO_P_DENSE_MXFP8_FUSED", "0") == "1"
)
# SGLANG_ERGO_P_WO_MXFP8: wo on MXFP8 weights too; under SGLANG_ERGO_SP_GEMM_COMM its
# input is quantized and the fused GEMM-RS runs the MXFP8 mainloop (BF16 partials).
_P_WO_MXFP8 = _P_DENSE_MXFP8 and os.environ.get("SGLANG_ERGO_P_WO_MXFP8", "0") == "1"
_wo_mxfp8_logged = False
# SGLANG_ERGO_P_WO_A2A: wo holds its full MXFP8 weight and, in sequence-parallel passes,
# each rank pulls its own tokens' attention output (MXFP8) from the peers and runs one
# GEMM on the full K instead of reduce-scattering full-width partials.
_P_WO_A2A = (
    _P_WO_MXFP8 and _SP_GEMM_COMM and os.environ.get("SGLANG_ERGO_P_WO_A2A", "0") == "1"
)
# SGLANG_ERGO_P_WO_A2A_BF16: the same exchange for a BF16 wo.
_P_WO_A2A_BF16 = (
    _SP_GEMM_COMM
    and not _P_WO_MXFP8
    and os.environ.get("SGLANG_ERGO_P_WO_A2A_BF16", "0") == "1"
)
_wo_a2a_logged = False
_mxfp8_ag_logged = False


class _ErgoMxfp8LinearMethod:
    """A dense linear on its load-time MXFP8 weight; activations quantized per call."""

    def process_weights_after_loading(self, layer) -> None:
        pass

    def apply(self, layer, x, bias=None):
        assert bias is None
        return _mxfp8_linear(layer, x)

    def apply_into(self, layer, x, out, bias=None):
        assert bias is None
        return _mxfp8_linear(layer, x, out=out)


class _ErgoMxfp8FullKMethod(_ErgoMxfp8LinearMethod):
    """SGLANG_ERGO_P_WO_A2A: a row-parallel linear that also holds the full
    [N, world * K] MXFP8 weight; its shard (`layer.weight`) is a column view of it."""

    def __init__(self, weight: torch.Tensor, weight_scale: torch.Tensor) -> None:
        self.full_weight = weight
        self.full_weight_scale = weight_scale


class _ErgoBf16FullKMethod(UnquantizedLinearMethod):
    """SGLANG_ERGO_P_WO_A2A_BF16: a row-parallel linear that also holds the full
    [N, world * K] BF16 weight; its shard (`layer.weight`) is a column view of it."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.full_weight = weight

    def apply(self, layer, x, bias=None):
        # Passes outside sequence parallelism: cuBLAS takes the strided shard as it is.
        return torch.nn.functional.linear(x, layer.weight, bias)


def _to_full_bf16(linear, group) -> None:
    w = linear.weight.data
    n, k = w.shape
    world, rank = group.world_size, group.rank_in_group
    shards = w.new_empty((world, n, k))
    torch.distributed.all_gather_into_tensor(
        shards, w.contiguous(), group=group.device_group
    )
    full = shards.permute(1, 0, 2).reshape(n, world * k)
    linear.weight = nn.Parameter(full[:, rank * k : (rank + 1) * k], requires_grad=False)
    linear.quant_method = _ErgoBf16FullKMethod(full)


def _mxfp8_quant(x: torch.Tensor):
    from flashinfer import mxfp8_quantize

    return mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32)


def _mxfp8_gemm(q, scale, layer, out=None) -> torch.Tensor:
    from flashinfer import mm_mxfp8

    return mm_mxfp8(
        q,
        # .contiguous(): the SGLANG_ERGO_P_WO_A2A shard is a column view (cutlass needs
        # a contiguous B); every other weight is contiguous and passes through.
        layer.weight.contiguous().t(),
        scale,
        layer.mxfp8_weight_scale,
        out=out,
        out_dtype=torch.bfloat16,
        use_8x4_sf_layout=False,
        backend=_MXFP8_BACKEND,
    )


def _mxfp8_linear(layer, x: torch.Tensor, out=None) -> torch.Tensor:
    x2 = x.reshape(-1, x.shape[-1])
    n = layer.weight.shape[0]
    if x2.shape[0] == 0:
        return x.new_empty((*x.shape[:-1], n)) if out is None else out
    q, scale = _mxfp8_quant(x2.contiguous())
    y = _mxfp8_gemm(q, scale, layer, out=out)
    return y if out is not None else y.view(*x.shape[:-1], n)


def _to_mxfp8(linear) -> int:
    """Replace `linear`'s BF16 [N, K] weight by MXFP8; returns the bytes freed."""
    from flashinfer import block_scale_interleave, mxfp8_quantize

    w = linear.weight.data
    n, k = w.shape
    q, scale = mxfp8_quantize(w.contiguous(), is_sf_swizzled_layout=False, alignment=32)
    scale = scale.view(torch.uint8).reshape(n, k // 32)
    freed = w.numel() * w.element_size() - q.numel() - scale.numel()
    linear.weight = nn.Parameter(q, requires_grad=False)
    swizzled = block_scale_interleave(scale.contiguous()).contiguous()
    linear.mxfp8_weight_scale = swizzled.t() if swizzled.ndim == 2 else swizzled
    linear.quant_method = _ErgoMxfp8LinearMethod()
    return freed


def _to_full_mxfp8(linear, group) -> int:
    """SGLANG_ERGO_P_WO_A2A: gather `linear`'s BF16 K shards over the attention TP group
    into the full [N, world * K] weight and quantize it (the same E4M3 values and
    scales as each shard alone: 32-blocks never cross a shard). The shard becomes a
    column view of it. Returns the bytes freed (negative: the full weight is larger)."""
    from flashinfer import block_scale_interleave, mxfp8_quantize

    w = linear.weight.data
    n, k = w.shape
    world, rank = group.world_size, group.rank_in_group
    shards = w.new_empty((world, n, k))
    torch.distributed.all_gather_into_tensor(
        shards, w.contiguous(), group=group.device_group
    )
    full = shards.permute(1, 0, 2).reshape(n, world * k)
    del shards
    q, scale = mxfp8_quantize(full, is_sf_swizzled_layout=False, alignment=32)
    del full
    scale = scale.view(torch.uint8).reshape(n, world * k // 32)
    full_scale = block_scale_interleave(scale.contiguous()).contiguous()
    shard_scale = block_scale_interleave(
        scale[:, rank * k // 32 : (rank + 1) * k // 32].contiguous()
    ).contiguous()
    freed = w.numel() * w.element_size() - q.numel() - full_scale.numel()
    freed -= shard_scale.numel()
    linear.weight = nn.Parameter(q[:, rank * k : (rank + 1) * k], requires_grad=False)
    linear.mxfp8_weight_scale = (
        shard_scale.t() if shard_scale.ndim == 2 else shard_scale
    )
    linear.quant_method = _ErgoMxfp8FullKMethod(
        q, full_scale.t() if full_scale.ndim == 2 else full_scale
    )
    return freed


def _mxfp8_all_gather_matmul(local, linear, group) -> torch.Tensor:
    """`all_gather(local) @ W.T` on MXFP8: each rank quantizes its own rows once, the
    peers' FP8 rows + scales (half the BF16 bytes) arrive by copy engine while the
    shards already here run their MXFP8 GEMMs (the f27 cuBLAS AG-GEMM schedule).
    `local` may come quantized, as `(q, scale)` (`_takes_mxfp8_rows`)."""
    import cuda.bindings.driver as cuda

    from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
        sp_collective_gemm_workspace,
    )

    q, scale = local if isinstance(local, tuple) else _mxfp8_quant(local.contiguous())
    rows, k = q.shape
    world, rank = group.world_size, group.rank_in_group
    out = q.new_empty((rows * world, linear.weight.shape[0]), dtype=torch.bfloat16)
    qb, sb = q.numel(), scale.numel() * scale.element_size()
    stride = -(-(qb + sb) // 256) * 256
    # The BF16 AG workspace holds 2 * rows * k bytes per rank: room for both.
    ws = sp_collective_gemm_workspace(
        "ag", group.device_group, -(-stride // (2 * k)), k, out, 64
    )
    storage = ws.storage.view(torch.uint8).view(-1)
    gathered = ws.gathered.view(torch.uint8).view(-1)
    main = torch.cuda.current_stream()
    ws.handle.barrier(channel=0)
    storage[:qb].copy_(q.view(torch.uint8).view(-1))
    storage[qb : qb + sb].copy_(scale.view(torch.uint8).view(-1))
    ws.flags.zero_()
    ws.handle.barrier(channel=0)
    ws.copy_stream.wait_stream(main)
    flag_base, flag_bytes = ws.flags.data_ptr(), ws.flags.element_size()
    with torch.cuda.stream(ws.copy_stream):
        stream = cuda.CUstream(ws.copy_stream.cuda_stream)
        for step in range(1, world):
            peer = (rank + step) % world
            (status,) = cuda.cuMemcpyDtoDAsync(
                gathered.data_ptr() + peer * stride,
                ws.handle.buffer_ptrs[peer],
                qb + sb,
                stream,
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"MXFP8 SP peer copy failed: {status}")
            (status,) = cuda.cuStreamWriteValue32(
                stream, cuda.CUdeviceptr(flag_base + peer * flag_bytes), 1, 0
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"MXFP8 SP readiness flag set failed: {status}")
    main_stream = cuda.CUstream(main.cuda_stream)
    for step in range(world):
        peer = (rank + step) % world
        if step:
            (status,) = cuda.cuStreamWaitValue32(
                main_stream,
                cuda.CUdeviceptr(flag_base + peer * flag_bytes),
                1,
                cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ,
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"MXFP8 SP readiness wait failed: {status}")
            buf = gathered[peer * stride : peer * stride + qb + sb]
            q_peer = buf[:qb].view(q.dtype).view(q.shape)
            scale_peer = buf[qb:].view(scale.dtype).view(scale.shape)
        else:
            q_peer, scale_peer = q, scale
        _mxfp8_gemm(q_peer, scale_peer, linear, out=out[peer * rows : (peer + 1) * rows])
    main.wait_stream(ws.copy_stream)
    return out


def _takes_mxfp8_rows(linear, seq_shard) -> bool:
    """Whether `seq_shard.gather_linear(linear, ...)` may take this rank's rows
    already in MXFP8 (SGLANG_ERGO_P_DENSE_MXFP8_FUSED)."""
    return (
        _P_DENSE_MXFP8_FUSED
        and seq_shard is not None
        and seq_shard.gemm_comm
        and linear is not None
        and isinstance(linear.quant_method, _ErgoMxfp8LinearMethod)
    )


def _projects_draft_hidden(projector, forward_mode, capture_hidden_mode) -> bool:
    """Whether a forward returns the DSpark draft's projected context rows in place
    of the packed aux captures. The model and `should_project_dspark_target_hidden`
    both decide with this."""
    return (
        projector is not None
        and forward_mode == ForwardMode.EXTEND
        and capture_hidden_mode is not None
        and capture_hidden_mode.is_full()
    )


def _sp_gemm_linear_ok(linear, x: torch.Tensor) -> bool:
    """A bias-free BF16 linear the f27 SP GEMM collectives take (N % 128, K % 8)."""
    weight = linear.weight
    return (
        isinstance(linear.quant_method, UnquantizedLinearMethod)
        and linear.bias is None
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and weight.is_contiguous()
        and weight.shape[0] % 128 == 0
        and weight.shape[1] % 8 == 0
    )


def _create_sp_gemm_workspaces(group, hidden_size: int, device, wo_k: int = 0) -> None:
    """A collective: the AG and RS symmetric workspaces at the largest pass, made
    before the KV cache is sized (they would otherwise grow on the first pass); with
    SGLANG_ERGO_P_WO_A2A also wo's heads-to-tokens workspace (`wo_k`: K per rank)."""
    from sglang.kernels.ops.communication.sp_collective_gemm import (
        _ag_tile,
        _rs_tile,
    )
    from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
        sp_collective_gemm_workspace,
    )
    from sglang.srt.layers.communication.ergo_seq_parallel import _max_pass_rows

    world = group.world_size
    rows = _max_pass_rows(world) // world
    if rows == 0:
        return
    x = torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device)
    ag_m = _ag_tile(hidden_size)[0]
    sp_collective_gemm_workspace(
        "ag", group.device_group, -(-rows // ag_m) * ag_m, hidden_size, x, ag_m
    )
    mma_m, mma_n, use_2cta, _ = _rs_tile(hidden_size)
    cta_m = mma_m // (2 if use_2cta else 1)
    sp_collective_gemm_workspace(
        "rs",
        group.device_group,
        world * (-(-rows // cta_m) * cta_m),
        hidden_size,
        x,
        cta_m,
        (cta_m, mma_n),
    )
    if _P_WO_A2A or _P_WO_A2A_BF16:
        from sglang.kernels.ops.communication.sp_heads_to_tokens import (
            heads_to_tokens_workspace,
        )

        heads_to_tokens_workspace(
            group.device_group, rows, wo_k, device, bf16=_P_WO_A2A_BF16
        )


def _log_sp_gemm_comm(seq_shard) -> None:
    global _sp_gemm_comm_logged
    if not _sp_gemm_comm_logged:
        # Once per process: the P log shows the overlapped path was taken.
        _sp_gemm_comm_logged = True
        if seq_shard.group.rank_in_group == 0:
            logger.info(
                "SGLANG_ERGO_SP_GEMM_COMM: copy-engine AG overlapped with the "
                "column-parallel GEMMs and GEMM-fused wo reduce-scatter (K <= %d) "
                "from %d tokens; first pass %d tokens",
                _SP_GEMM_RS_MAX_K,
                _SP_GEMM_COMM_MIN_TOKENS,
                seq_shard.num_tokens,
            )


class _SeqShard:
    """This rank's token rows of a sequence-parallel extend pass.

    The pass's `num_tokens` rows split into one contiguous slice of `rows` =
    ceil(num_tokens / size) per rank of the attention TP group, the last
    slices zero-padded. The fp32 residual stream and every norm stay on these
    rows: a row-parallel projection's partial sums are reduce-scattered onto
    them instead of all-reduced, and a column-parallel projection's input is
    all-gathered from them. Padding rows stay zero through every block (each
    branch maps a zero row to a zero row) and are dropped by the final gather.
    """

    def __init__(
        self,
        num_tokens: int,
        group,
        *,
        hidden_size: int,
        multimem: Optional[MultimemPlane] = None,
    ) -> None:
        self.group = group
        self.num_tokens = num_tokens
        self.rows = -(-num_tokens // group.world_size)
        self.padded_tokens = self.rows * group.world_size
        self.first_row = group.rank_in_group * self.rows
        # Rows holding tokens: the routed experts see only these, the same
        # slice the replicated path routes on this rank.
        self.num_real_rows = min(max(num_tokens - self.first_row, 0), self.rows)
        self.hidden_size = hidden_size
        # NVLS collectives on hidden-wide BF16 rows when the pass fits the
        # buffers; NCCL otherwise.
        self.multimem = (
            multimem
            if multimem is not None and multimem.fits(self.padded_tokens, hidden_size)
            else None
        )
        self.gemm_comm = _SP_GEMM_COMM and self.padded_tokens >= _SP_GEMM_COMM_MIN_TOKENS

    def shard(self, full: torch.Tensor) -> torch.Tensor:
        """This rank's rows of [num_tokens, ...] that every rank holds whole."""
        return self.pad_rows(full[self.first_row : self.first_row + self.num_real_rows])

    def pad_rows(self, local: torch.Tensor) -> torch.Tensor:
        """This rank's [num_real_rows, ...] zero-padded to [rows, ...]."""
        if local.shape[0] == self.rows:
            return local
        padded = local.new_zeros((self.rows, *local.shape[1:]))
        padded[: local.shape[0]] = local
        return padded

    def pad(self, full: torch.Tensor) -> torch.Tensor:
        """[num_tokens, ...] zero-padded to [padded_tokens, ...]."""
        if full.shape[0] == self.padded_tokens:
            return full
        padded = full.new_empty((self.padded_tokens, *full.shape[1:]))
        padded[: full.shape[0]] = full
        padded[full.shape[0] :].zero_()
        return padded

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        """Every rank's rows, [padded_tokens, ...]; the first `num_tokens`
        are the pass's tokens in order. On the multimem path the result is a
        view that the next gather overwrites."""
        if (
            self.multimem is not None
            and local.dtype == torch.bfloat16
            and local.shape[-1] == self.hidden_size
        ):
            return self.multimem.all_gather(local)
        return layernorm_sp.all_gather_token_rows(local, group=self.group)

    def gather_linear(self, linear, local: torch.Tensor) -> torch.Tensor:
        """`linear` of every rank's rows, [padded_tokens, out] in rank order (the
        first `num_tokens` are the pass's tokens). Under SGLANG_ERGO_SP_GEMM_COMM the
        peer rows arrive by copy engine while the GEMMs of the shards already here
        run (bit-identical to gather then GEMM)."""
        if self.gemm_comm and isinstance(linear.quant_method, _ErgoMxfp8LinearMethod):
            global _mxfp8_ag_logged
            if not _mxfp8_ag_logged:
                _mxfp8_ag_logged = True
                if self.group.rank_in_group == 0:
                    logger.info(
                        "SGLANG_ERGO_P_DENSE_MXFP8: copy-engine AG of MXFP8 rows + "
                        "per-shard MXFP8 GEMMs (%s); first pass %d tokens",
                        _MXFP8_BACKEND,
                        self.num_tokens,
                    )
            return _mxfp8_all_gather_matmul(local, linear, self.group)
        if self.gemm_comm and _sp_gemm_linear_ok(linear, local):
            from sglang.kernels.ops.communication.sp_collective_gemm import (
                all_gather_matmul,
            )
            from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
                sp_collective_gemm_workspace,
            )

            _log_sp_gemm_comm(self)
            return all_gather_matmul(
                local.contiguous(),
                linear.weight,
                self.group.device_group,
                workspace=sp_collective_gemm_workspace,
            )
        output, _ = linear(self.gather(local))
        return output

    def row_parallel(self, linear: RowParallelLinear, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the TP sum of `linear(x)`, where `x` holds every
        token (`num_tokens` or `padded_tokens` rows, padding zero). On the
        multimem path the GEMM writes its partial sums straight into the
        symmetric buffer the reduce-scatter reads. Under SGLANG_ERGO_SP_GEMM_COMM
        the reduce-scatter runs inside the GEMM (multicast FP32-accumulated reduce
        of each tile's BF16 partials as the ranks finish it). Under
        SGLANG_ERGO_P_WO_A2A a linear with its full MXFP8 weight pulls its rows of every
        rank's input instead and runs one GEMM on the full K."""
        if isinstance(linear.quant_method, _ErgoMxfp8FullKMethod):
            from sglang.kernels.ops.communication.sp_heads_to_tokens import (
                heads_to_tokens_matmul_mxfp8,
            )

            global _wo_a2a_logged
            if not _wo_a2a_logged:
                _wo_a2a_logged = True
                if self.group.rank_in_group == 0:
                    logger.info(
                        "SGLANG_ERGO_P_WO_A2A: heads-to-tokens MXFP8 %s (copy-engine "
                        "pull + full-K GEMM); first pass %d tokens",
                        tuple(linear.quant_method.full_weight.shape),
                        self.num_tokens,
                    )
            return heads_to_tokens_matmul_mxfp8(
                self.pad(x),
                linear.quant_method.full_weight,
                linear.quant_method.full_weight_scale,
                self.group.device_group,
            )
        if isinstance(linear.quant_method, _ErgoBf16FullKMethod):
            from sglang.kernels.ops.communication.sp_heads_to_tokens import (
                heads_to_tokens_matmul,
            )

            if not _wo_a2a_logged:
                _wo_a2a_logged = True
                if self.group.rank_in_group == 0:
                    logger.info(
                        "SGLANG_ERGO_P_WO_A2A_BF16: heads-to-tokens BF16 %s (copy-engine "
                        "pull + full-K GEMM); first pass %d tokens",
                        tuple(linear.quant_method.full_weight.shape),
                        self.num_tokens,
                    )
            return heads_to_tokens_matmul(
                self.pad(x), linear.quant_method.full_weight, self.group.device_group
            )
        if (
            self.gemm_comm
            and _P_WO_MXFP8
            and linear.weight.shape[1] <= _SP_GEMM_RS_MAX_K
            and isinstance(linear.quant_method, _ErgoMxfp8LinearMethod)
        ):
            from sglang.kernels.ops.communication.sp_collective_gemm import (
                matmul_reduce_scatter_mxfp8,
            )
            from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
                sp_collective_gemm_workspace,
            )

            global _wo_mxfp8_logged
            if not _wo_mxfp8_logged:
                _wo_mxfp8_logged = True
                if self.group.rank_in_group == 0:
                    logger.info(
                        "SGLANG_ERGO_P_WO_MXFP8: fused MXFP8 GEMM-RS for %s; first pass "
                        "%d tokens",
                        tuple(linear.weight.shape),
                        self.num_tokens,
                    )
            _log_sp_gemm_comm(self)
            return matmul_reduce_scatter_mxfp8(
                self.pad(x),
                linear.weight,
                linear.mxfp8_weight_scale,
                self.group.device_group,
                quantize=_mxfp8_quant,
                workspace=sp_collective_gemm_workspace,
            )
        if (
            self.gemm_comm
            and linear.weight.shape[1] <= _SP_GEMM_RS_MAX_K
            and _sp_gemm_linear_ok(linear, x)
        ):
            from sglang.kernels.ops.communication.sp_collective_gemm import (
                matmul_reduce_scatter,
            )
            from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
                sp_collective_gemm_workspace,
            )

            _log_sp_gemm_comm(self)
            return matmul_reduce_scatter(
                self.pad(x),
                linear.weight,
                self.group.device_group,
                workspace=sp_collective_gemm_workspace,
            )
        if not (
            self.multimem is not None
            and x.dtype == torch.bfloat16
            and linear.output_size == self.hidden_size
            and isinstance(
                linear.quant_method, (UnquantizedLinearMethod, _ErgoMxfp8LinearMethod)
            )
        ):
            output, _ = linear(self.pad(x), skip_all_reduce=True)
            return self.reduce_scatter(output)
        partial = self.multimem.partial_rows(self.padded_tokens)
        linear(x, skip_all_reduce=True, output_tensor=partial[: x.shape[0]])
        partial[x.shape[0] :].zero_()
        return self.multimem.reduce_scatter(partial)

    def reduce_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the sum over ranks of [num_tokens or
        padded_tokens, ...]."""
        if partial.shape[0] not in (self.num_tokens, self.padded_tokens):
            raise ValueError(
                f"Expected {self.num_tokens} or {self.padded_tokens} partial rows, "
                f"got {partial.shape[0]}"
            )
        return layernorm_sp.reduce_scatter_token_rows(
            self.pad(partial), group=self.group
        )

    def gather_outputs(
        self, hidden_states: torch.Tensor, aux_hidden_states: list[torch.Tensor]
    ) -> tuple[torch.Tensor, Optional[AuxHiddenStates]]:
        """The model's outputs for every token in order: the LM head and the
        draft model read all of them. The aux captures go in one gather,
        packed as the logits processor would pack them. NCCL: the outputs
        outlive the pass, so they cannot be views of the multimem buffers."""
        hidden_states = layernorm_sp.all_gather_token_rows(
            hidden_states, group=self.group
        )[: self.num_tokens]
        if not aux_hidden_states:
            return hidden_states, None
        packed = layernorm_sp.all_gather_token_rows(
            pack_aux_hidden_states(aux_hidden_states), group=self.group
        )
        return hidden_states, packed[: self.num_tokens]

    def gather_projected_outputs(
        self,
        hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor],
        projector: Callable[[torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`gather_outputs` with the draft's context projection run on this rank's
        rows first: one hidden-wide gather instead of the K x hidden one, and the
        fc on this rank's rows instead of every token on every rank."""
        global _draft_fc_rows_logged
        hidden_states = layernorm_sp.all_gather_token_rows(
            hidden_states, group=self.group
        )[: self.num_tokens]
        projected = projector(pack_aux_hidden_states(aux_hidden_states))
        if not _draft_fc_rows_logged:
            _draft_fc_rows_logged = True
            if self.group.rank_in_group == 0:
                logger.info(
                    "SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS: first sequence-parallel "
                    "pass %d tokens, draft fc on %d rows per rank, gathers %d-wide "
                    "rows",
                    self.num_tokens,
                    projected.shape[0],
                    projected.shape[-1],
                )
        gathered = layernorm_sp.all_gather_token_rows(projected, group=self.group)
        return hidden_states, gathered[: self.num_tokens]


def _prefill_seq_shard(
    forward_batch: ForwardBatch, num_tokens: int, hidden_size: int
) -> Optional[_SeqShard]:
    """The rows of this pass under SGLANG_ERGO_PREFILL_SEQ_PARALLEL (or, with
    MegaMoE, SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL), or None to keep every token on
    every rank. Every rank of the attention TP group runs the same batch, so
    all take the same decision."""
    if use_ergo_jit_megamoe():
        # The in-tree JIT MegaMoE (SGLANG_ERGO_MEGAMOE_IMPL=jit) has no rows-only
        # forward: its extends stay replicated whatever the knobs say.
        enabled = False
    elif use_ergo_mega_moe():
        # DeepGEMM MegaMoE must return this rank's rows only, which its own knob
        # turns on; SGLANG_ERGO_PREFILL_SEQ_PARALLEL alone keeps its extends
        # replicated.
        enabled = _MEGA_MOE_SEQ_PARALLEL
    else:
        enabled = _PREFILL_SEQ_PARALLEL
    if (
        not enabled
        # Extend only: decode, target verify, mixed and idle passes keep the
        # all-reduce path, and so do their CUDA graphs.
        or forward_batch.forward_mode != ForwardMode.EXTEND
        or num_tokens < _PREFILL_SEQ_PARALLEL_MIN_TOKENS
        or get_parallel().attn_tp_size == 1
        or is_dp_attention_enabled()
        or torch.cuda.is_current_stream_capturing()
        or is_in_breakable_cuda_graph()
        or is_in_tc_piecewise_cuda_graph()
    ):
        return None
    seq_shard = _SeqShard(
        num_tokens,
        get_parallel().attn_tp_group,
        hidden_size=hidden_size,
        multimem=get_multimem_plane(hidden_size),
    )
    global _prefill_seq_parallel_logged
    if not _prefill_seq_parallel_logged:
        _prefill_seq_parallel_logged = True
        if seq_shard.group.rank_in_group == 0:
            logger.info(
                "Ergo prefill sequence parallelism on: %d tokens -> %d rows per "
                "rank (min %d tokens, MegaMoE %s, multimem collectives %s)",
                num_tokens,
                seq_shard.rows,
                _PREFILL_SEQ_PARALLEL_MIN_TOKENS,
                use_ergo_mega_moe(),
                seq_shard.multimem is not None,
            )
    return seq_shard


def _make_decode_slices(
    config: ErgoConfig, layers: nn.ModuleList
) -> Optional[DecodeSlices]:
    """SGLANG_ERGO_DECODE_SLICES' buffers on the attention TP group (a collective,
    before the KV cache is sized and CUDA graphs are captured), or None where the
    sliced path does not apply: every MoE layer must route this rank's slice through
    the JIT MegaMoE with the shared expert split over attention TP."""
    parallel = get_parallel()
    rows = (get_exec().graph.cuda_graph_config.decode.max_bs or 0) * (
        get_spec().speculative_num_draft_tokens or 1
    )
    feed_forwards = [layer.feed_forward for layer in layers]
    if not (
        parallel.attn_tp_size > 1
        and rows > 0
        and all(
            isinstance(f, ErgoReluSquaredFeedForward)
            or (
                isinstance(f, ErgoMoEFeedForward)
                and f.use_megamoe
                and not (f.use_mega_moe or f.allreduce_ep)
                and f.shard_shared_expert
                and f.persistent_experts is None
            )
            for f in feed_forwards
        )
    ):
        logger.warning(
            "SGLANG_ERGO_DECODE_SLICES: needs attention TP > 1, a decode graph size "
            "and JIT MegaMoE layers with the shared expert on attention TP; off"
        )
        return None
    slices = DecodeSlices(parallel.attn_tp_group, config.hidden_size, rows)
    if parallel.attn_tp_group.rank_in_group == 0:
        logger.info(
            "SGLANG_ERGO_DECODE_SLICES: residual stream sliced over attention TP%d in "
            "decode passes of up to %d rows (2 x %.1f MB symmetric); the shared "
            "expert's rows reduced %s",
            slices.world_size,
            slices.max_rows,
            slices.partial.numel() * 2 / 2**20,
            "on a side stream under MegaMoE"
            if _DECODE_SLICES == 2
            else "in the kernel",
        )
    return slices


def _max_group_tokens(num_tokens: int) -> int:
    """The largest attention DP group's token count, as the MegaMoE path sizes it."""
    dp_counts = get_dp_global_num_tokens() if is_dp_attention_enabled() else None
    return max(dp_counts) if dp_counts else num_tokens


class ErgoModel(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.compute_dtype = torch.get_default_dtype()
        if config.num_experts:
            for layer_id in range(config.num_dense_blocks, config.num_hidden_layers):
                if _keeps_experts_in_host_memory(config, layer_id):
                    _validate_host_backed_experts(quant_config, layer_id=layer_id)
                    break
        self.tok_embeddings = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            # The trainer embeds in fp32.
            params_dtype=torch.float32,
            prefix=add_prefix("tok_embeddings", prefix),
            use_attn_tp_group=is_dp_attention_enabled(),
        )
        self.layers = nn.ModuleList(
            ErgoBlock(
                config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=add_prefix(f"layers.{layer_id}", prefix),
            )
            for layer_id in range(config.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        if (_PREFILL_SEQ_PARALLEL or _MEGA_MOE_SEQ_PARALLEL) and not (
            is_dp_attention_enabled()
        ):
            # A collective: every rank makes the multimem buffers here, before
            # the KV cache is sized and CUDA graphs are captured.
            get_multimem_plane(config.hidden_size)
            if _SP_GEMM_COMM and get_parallel().attn_tp_size > 1:
                group = get_parallel().attn_tp_group
                _create_sp_gemm_workspaces(
                    group,
                    config.hidden_size,
                    torch.device("cuda", torch.cuda.current_device()),
                    config.num_attention_heads * config.head_dim // group.world_size,
                )
        self.decode_slices = (
            _make_decode_slices(config, self.layers) if _DECODE_SLICES else None
        )
        # Set by speculative decoding (DSpark/DFlash) to the layers whose
        # outputs the draft model conditions on.
        self.aux_capture_layer_ids: tuple[int, ...] = ()
        self.draft_projector: Optional[Callable[[torch.Tensor], torch.Tensor]] = None

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[AuxHiddenStates]]:
        if input_embeds is None:
            input_embeds = self.tok_embeddings(input_ids)
        residual_stream = input_embeds.float()
        seq_shard = _prefill_seq_shard(
            forward_batch, residual_stream.shape[0], residual_stream.shape[1]
        )
        if seq_shard is not None:
            residual_stream = seq_shard.shard(residual_stream)
        # A blend into the residual stream also norms it for the next sublayer,
        # so a block takes its attention input and the norm of what follows it.
        hidden_states = (
            self.layers[0].attention_norm(residual_stream).to(self.compute_dtype)
        )
        slices = self._decode_slices(forward_batch, residual_stream.shape[0])
        if slices is not None:
            residual_stream = residual_stream[slices.own_rows(residual_stream.shape[0])]
        next_norms = [layer.attention_norm for layer in self.layers[1:]] + [self.norm]
        next_linears = [layer.attention.wqkv for layer in self.layers[1:]] + [None]
        aux_hidden_states = []
        for layer_id, layer in enumerate(self.layers):
            residual_stream, hidden_states = layer(
                residual_stream,
                hidden_states,
                next_norm=next_norms[layer_id],
                positions=positions,
                forward_batch=forward_batch,
                seq_shard=seq_shard,
                next_linear=next_linears[layer_id],
                slices=slices,
            )
            if layer_id in self.aux_capture_layer_ids:
                aux_hidden_states.append(residual_stream.to(self.compute_dtype))
        project = bool(aux_hidden_states) and _projects_draft_hidden(
            self.draft_projector,
            forward_batch.forward_mode,
            forward_batch.capture_hidden_mode,
        )
        if slices is not None:
            # `hidden_states` is a view of the slices' gathered rows, which the next
            # pass overwrites; the aux captures are this rank's rows.
            aux = (
                get_parallel().attn_tp_group.all_gather(
                    pack_aux_hidden_states(aux_hidden_states).contiguous(), dim=0
                )
                if aux_hidden_states
                else None
            )
            return hidden_states.clone(), aux
        if seq_shard is not None:
            if project:
                return seq_shard.gather_projected_outputs(
                    hidden_states, aux_hidden_states, self.draft_projector
                )
            return seq_shard.gather_outputs(hidden_states, aux_hidden_states)
        if project:
            # A replicated extend projects every row here, as the draft would.
            return hidden_states, self.draft_projector(
                pack_aux_hidden_states(aux_hidden_states)
            )
        return hidden_states, aux_hidden_states or None

    def _decode_slices(self, forward_batch: ForwardBatch, num_tokens: int):
        """The decode slices for this pass, or None for the replicated residual
        stream. Every rank of an attention TP group runs the same batch, so all
        take the same decision."""
        slices = self.decode_slices
        mode = forward_batch.forward_mode
        if (
            slices is None
            or not slices.fits(num_tokens)
            or not (mode.is_decode() or mode.is_target_verify())
        ):
            return None
        moe = next(
            layer.feed_forward
            for layer in self.layers
            if isinstance(layer.feed_forward, ErgoMoEFeedForward)
        )
        max_group_tokens = _max_group_tokens(num_tokens)
        return slices if moe.uses_megamoe_for_tokens(max_group_tokens) else None


class ErgoForCausalLM(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.model = ErgoModel(config, quant_config, prefix)
        self.output = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("output", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)
        self.vr_gemm_table = _register_vr_gemm_table()
        self.online_rebalance = None

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        # Online placement permutes the router itself and needs no remap table.
        from sglang.srt.runtime_context import get_exec

        moe = get_exec().moe
        if moe.init_expert_location == "trivial" or moe.enable_eplb:
            return None
        from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation

        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers, num_logical_experts=config.num_experts
        )

    def precompile_kernels_after_loading(self) -> None:
        if envs.SGLANG_ERGO_ONLINE_EPLB.is_set():
            from sglang.srt.layers.moe.ergo_expert_rebalance import (
                make_ergo_online_rebalance,
            )

            self.online_rebalance = make_ergo_online_rebalance(
                self, get_parallel().moe_ep_group.device_group
            )
        if self.vr_gemm_table and precompile_splitk_tactics(
            keys={**_VR_SPLITK_CLUSTER, **_VR_SPLITK_WARP}
        ):
            logger.info(
                "Ergo VR200 BF16 GEMM table on (SGLANG_OPT_ERGO_VR_GEMM_TABLE): "
                "%d split-K tactics precompiled",
                len(_VR_SPLITK_CLUSTER) + len(_VR_SPLITK_WARP),
            )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> LogitsProcessorOutput:
        hidden_states, aux_hidden_states = self.model(
            input_ids, positions, forward_batch, input_embeds
        )
        output = self.logits_processor(
            input_ids,
            hidden_states,
            self.output,
            forward_batch,
            aux_hidden_states=aux_hidden_states,
        )
        if self.online_rebalance is not None:
            self.online_rebalance.on_forward_pass_end()
        return output

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        expected_names = _checkpoint_weight_names(self)
        loaded_names = set()
        # An expert stack may come whole or as slabs named `<stack>[first:end]`.
        num_loaded_local_experts: dict[str, int] = {}
        for checkpoint_name, weight in weights:
            name, first_expert_id = _split_expert_slab_name(checkpoint_name)
            # Checkpoint names address the transformer body from the root.
            if not name.startswith("output."):
                name = f"model.{name}"
            if name not in expected_names:
                raise ValueError(
                    f"Unexpected Ergo checkpoint weight: {checkpoint_name}"
                )
            module_name, _, leaf_name = name.rpartition(".")
            module = self.get_submodule(module_name)
            if isinstance(module, ErgoMoEFeedForward) and leaf_name in (
                _expert_stack_params(module)
            ):
                if module.persistent_experts is not None:
                    assert module.local_logical_expert_ids is None
                    module.persistent_experts.load_slab(
                        leaf_name=leaf_name,
                        experts=weight,
                        first_expert_id=first_expert_id,
                    )
                num_loaded_local_experts[name] = num_loaded_local_experts.get(
                    name, 0
                ) + _load_experts(
                    module,
                    leaf_name=leaf_name,
                    experts=weight,
                    first_expert_id=first_expert_id,
                )
            else:
                _load_checkpoint_weight(module, leaf_name=leaf_name, weight=weight)
                loaded_names.add(name)
        for name, num_loaded in num_loaded_local_experts.items():
            num_local_experts = self.get_submodule(
                name.rpartition(".")[0]
            ).experts.num_local_experts
            if num_loaded != num_local_experts:
                raise ValueError(
                    f"Ergo checkpoint has {num_loaded} of this rank's "
                    f"{num_local_experts} experts for {name}"
                )
            loaded_names.add(name)
        missing_names = sorted(expected_names - loaded_names)
        if missing_names:
            raise ValueError(f"Missing Ergo checkpoint weights: {missing_names[:10]}")
        self.post_load_weights()

    def post_load_weights(self) -> None:
        """Derive what depends on the weights; loaders that skip `load_weights`
        (dummy weights) call this themselves."""
        persistent_layers = []
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.refresh_coefficients()
            elif isinstance(module, ErgoMoEFeedForward):
                if module.local_logical_expert_ids is not None:
                    scale = module.expert_output_norm.scale.data
                    module.local_expert_norm_scale_buf = scale.index_select(
                        0, module.local_logical_expert_ids.to(scale.device)
                    ).contiguous()
                    if not getattr(ErgoForCausalLM, '_static_map_logged', False):
                        ErgoForCausalLM._static_map_logged = True
                        ids = module.local_logical_expert_ids
                        logger.info(
                            'Ergo static expert placement on: EP rank %d slots [%d, %d) of %d, '
                            'first MoE layer logical ids %s',
                            get_parallel().moe_ep_rank, module.first_local_expert_id,
                            module.end_local_expert_id, module.experts.num_experts, ids[:8].tolist(),
                        )
                if module.persistent_experts is not None:
                    persistent_layers.append(module)
        if persistent_layers:
            for module in persistent_layers:
                module.persistent_experts.finalize(
                    output_norm_scale=module.expert_output_norm.scale.data
                )
            init_ergo_persistent_experts_runtime(
                group=get_parallel().attn_tp_group,
                ep_rank=get_parallel().moe_ep_rank,
            )
        if _P_DENSE_MXFP8:
            self._dense_to_mxfp8()
        if _P_WO_A2A_BF16:
            for layer in self.model.layers:
                _to_full_bf16(layer.attention.wo, get_parallel().attn_tp_group)

    def _dense_to_mxfp8(self) -> None:
        """SGLANG_ERGO_P_DENSE_MXFP8: quantize the dense linears once, then tune
        each (N, K) at prefill sizes so the first passes run the tuned tactic."""
        rs_fused_max_k = _SP_GEMM_RS_MAX_K if _SP_GEMM_COMM else 0
        counts: dict[str, int] = {}
        shapes = {}
        freed = 0
        for layer in self.model.layers:
            ff = layer.feed_forward
            targets = [("wqkv", layer.attention.wqkv)]
            if _P_WO_MXFP8:
                targets.append(("wo", layer.attention.wo))
            if isinstance(ff, ErgoMoEFeedForward):
                targets.append(("shared_up_proj", ff.shared_up_proj))
                if not ff.shard_shared_expert:
                    targets.append(("shared_down_proj", ff.shared_down_proj))
                elif ff.shared_down_proj.weight.shape[1] > rs_fused_max_k:
                    targets.append(("shared_down_proj", ff.shared_down_proj))
            elif isinstance(ff, ErgoSwiGLUFeedForward):
                targets.append(("up_gate", ff.up_gate))
                if ff.down.weight.shape[1] > rs_fused_max_k:
                    targets.append(("down", ff.down))
            elif isinstance(ff, ErgoReluSquaredFeedForward):
                targets.append(("up", ff.up))
                if ff.down.weight.shape[1] > rs_fused_max_k:
                    targets.append(("down", ff.down))
            for name, linear in targets:
                if _P_DENSE_MXFP8_SHARED_ONLY and not name.startswith("shared_"):
                    continue
                if linear.bias is not None or linear.weight.dtype != torch.bfloat16:
                    continue
                if name == "wo" and _P_WO_A2A:
                    freed += _to_full_mxfp8(linear, get_parallel().attn_tp_group)
                else:
                    freed += _to_mxfp8(linear)
                counts[name] = counts.get(name, 0) + 1
                shapes.setdefault(tuple(linear.weight.shape), linear)
        from flashinfer.autotuner import autotune

        device = next(iter(shapes.values())).weight.device
        with torch.inference_mode(), autotune(True):
            for (_, k), linear in shapes.items():
                for m in (32768, 16384, 8192, 4096, 2048):
                    x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
                    _mxfp8_linear(linear, x)
                    del x
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if get_parallel().tp_rank == 0:
            logger.info(
                "SGLANG_ERGO_P_DENSE_MXFP8: dense linears on MXFP8 weights %s, "
                "(N, K) tuned %s, backend %s, %.2f GiB freed per rank, fused "
                "producers (SGLANG_ERGO_P_DENSE_MXFP8_FUSED) %s, wo fused MXFP8 GEMM-RS "
                "(SGLANG_ERGO_P_WO_MXFP8) %s, wo heads-to-tokens "
                "(SGLANG_ERGO_P_WO_A2A) %s",
                counts,
                sorted(shapes),
                _MXFP8_BACKEND,
                freed / 2**30,
                _P_DENSE_MXFP8_FUSED,
                _P_WO_MXFP8,
                _P_WO_A2A,
            )

    def get_input_embeddings(self) -> nn.Module:
        return self.model.tok_embeddings

    @property
    def lm_head(self) -> nn.Module:
        return self.output

    def get_embed_and_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.tok_embeddings.weight, self.output.weight

    def get_attention_sliding_window_size(self) -> int:
        return self.config.local_attention_window - 1

    @property
    def capture_aux_hidden_states(self) -> bool:
        return bool(self.model.aux_capture_layer_ids)

    def set_dspark_target_hidden_projector(
        self,
        projector: Callable[[torch.Tensor], torch.Tensor],
        *,
        num_context_features: int,
    ) -> bool:
        """SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS: run the DSpark draft's context
        projection inside the extend forward, on each rank's rows, and return its
        result in place of the packed aux captures."""
        if not _DRAFT_FC_ROWS:
            return False
        if is_dp_attention_enabled() or num_context_features != len(
            self.model.aux_capture_layer_ids
        ):
            logger.warning(
                "SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS is set but not used: DP "
                "attention %s, %d draft context features vs %d captured layers",
                is_dp_attention_enabled(),
                num_context_features,
                len(self.model.aux_capture_layer_ids),
            )
            return False
        self.model.draft_projector = projector
        if get_parallel().tp_rank == 0:
            logger.info(
                "Ergo DSpark prefill context fc on each rank's rows + one NCCL gather "
                "(SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS)"
            )
        return True

    def should_project_dspark_target_hidden(
        self, *, forward_mode: ForwardMode, capture_hidden_mode
    ) -> bool:
        return _projects_draft_hidden(
            self.model.draft_projector, forward_mode, capture_hidden_mode
        )

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if not all(0 <= layer_id < len(self.model.layers) for layer_id in layer_ids):
            raise ValueError(f"Capture layer ids out of range: {layer_ids}")
        self.model.aux_capture_layer_ids = tuple(layer_ids)

    def _resolve_uniform_megamoe_layer(self) -> Optional[ErgoMoEFeedForward]:
        moe_layers = [
            (layer_id, layer.feed_forward)
            for layer_id, layer in enumerate(self.model.layers)
            if isinstance(layer.feed_forward, ErgoMoEFeedForward)
        ]
        if not moe_layers:
            return None
        parallel = get_parallel()
        first_active = next((moe for _, moe in moe_layers if moe.use_megamoe), None)
        if first_active is None or first_active.attn_tp_size != parallel.moe_ep_size:
            return None

        ready_layers: list[int] = []
        unready_layers: list[int] = []
        for layer_id, moe in moe_layers:
            if moe.use_megamoe and is_mega_moe_experts_ready(moe.experts):
                ready_layers.append(layer_id)
            else:
                unready_layers.append(layer_id)
        if ready_layers and unready_layers:
            raise ValueError(
                "Mixed Ergo MegaMoE and fallback MoE layer readiness is unsupported "
                f"with --moe-a2a-backend megamoe on attn_tp_rank={parallel.attn_tp_rank}, "
                f"moe_ep_rank={parallel.moe_ep_rank}: ready_layers={ready_layers}, "
                f"unready_layers={unready_layers} (cannot share a single "
                "sharded/global num_token_non_padded graph slot)."
            )
        return first_active

    def attn_tp_sequence_sharded(self, num_tokens: int) -> bool:
        moe = self._resolve_uniform_megamoe_layer()
        if moe is None:
            return True
        return moe.uses_megamoe_for_tokens(num_tokens)


class ErgoBlock(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        *,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        self.compute_dtype = torch.get_default_dtype()
        self.attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.attention = ErgoAttention(
            config, layer_id=layer_id, prefix=add_prefix("attention", prefix)
        )
        self.post_attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_attention_residual = ErgoResidual(hidden_size)
        self.ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.feed_forward = _make_feed_forward(
            config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("feed_forward", prefix),
        )
        self.post_ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_ffn_residual = ErgoResidual(hidden_size)

    def forward(
        self,
        residual_stream: torch.Tensor,
        attention_input: torch.Tensor,
        *,
        next_norm: ErgoRMSNorm,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
        next_linear: Optional[nn.Module] = None,
        slices: Optional[DecodeSlices] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`attention_input` is `attention_norm` of the residual stream in the
        compute dtype. Returns the new residual stream and `next_norm` of it in
        the compute dtype, the input of whatever follows this block. With
        `seq_shard`, all three hold this rank's rows only, and the two inputs may
        be those rows in MXFP8, `(q, scale)`, for `wqkv` and `next_linear`.
        With `slices`, the residual stream holds this rank's rows only."""
        if slices is not None:
            return self._forward_slices(
                residual_stream,
                attention_input,
                next_norm,
                positions,
                forward_batch,
                slices,
            )
        attention_output = self.attention(
            attention_input,
            positions=positions,
            forward_batch=forward_batch,
            seq_shard=seq_shard,
        )
        fuse_moe_out = (
            _FUSE_FFN_OUT_NORMS
            and (seq_shard is None or _P_DENSE_MXFP8_FUSED)
            and isinstance(self.feed_forward, ErgoMoEFeedForward)
        )
        residual_stream, ffn_input, ffn_rows = _blend_branch(
            attention_output,
            residual_stream,
            branch_norm=self.post_attention_norm,
            blend=self.post_attention_residual,
            next_norm=self.ffn_norm,
            mxfp8=fuse_moe_out
            and seq_shard is not None
            and self.feed_forward.takes_mxfp8_rows(),
        )
        # The next block's wqkv then reads only the MXFP8 rows: no BF16 copy.
        next_mxfp8 = _takes_mxfp8_rows(next_linear, seq_shard)
        if fuse_moe_out and ffn_input.shape[0] > 0:
            if seq_shard is None:
                shared, routed = self.feed_forward.forward_parts(ffn_input, forward_batch)
            else:
                shared, routed = self.feed_forward.seq_parallel_parts(
                    ffn_input, seq_shard, ffn_rows
                )
            if shared.dtype == routed.dtype == ffn_input.dtype:
                out = ergo_moe_out_norm_residual_norm(
                    shared,
                    routed,
                    residual_stream,
                    shared_norm_weight=self.feed_forward.shared_expert_output_norm.scale,
                    branch_norm_weight=self.post_ffn_norm.weight,
                    branch_coefficient=self.post_ffn_residual.branch_coefficient,
                    residual_coefficient=self.post_ffn_residual.residual_coefficient,
                    next_norm_weight=next_norm.weight,
                    eps=self.post_ffn_norm.eps,
                    mxfp8=next_mxfp8,
                    store_next=not next_mxfp8,
                )
                return (out[0], out[2]) if next_mxfp8 else out
            ffn_output = fused_rmsnorm(
                shared,
                self.feed_forward.shared_expert_output_norm.scale,
                self.feed_forward.rms_norm_eps,
                residual=routed,
            ).to(ffn_input.dtype)
        else:
            ffn_output = self.feed_forward(
                ffn_input, forward_batch, seq_shard=seq_shard
            )
        residual_stream, hidden_states, rows = _blend_branch(
            ffn_output,
            residual_stream,
            branch_norm=self.post_ffn_norm,
            blend=self.post_ffn_residual,
            next_norm=next_norm,
            mxfp8=next_mxfp8,
            store_next=not next_mxfp8,
        )
        return residual_stream, rows if next_mxfp8 else hidden_states

    def _forward_slices(
        self,
        residual_stream: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm: ErgoRMSNorm,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        slices: DecodeSlices,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`forward` with the residual stream sliced (SGLANG_ERGO_DECODE_SLICES):
        each row-parallel projection writes its TP-partial output into the slices'
        `partial`, and one kernel reduces this rank's rows, blends them in and
        gathers the next sublayer's input."""
        num_rows = attention_input.shape[0]
        partial = slices.partial[:num_rows]
        self.attention(
            attention_input,
            positions=positions,
            forward_batch=forward_batch,
            partial_out=partial,
        )
        residual_stream, ffn_input = slices.reduce_norm_gather(
            num_rows,
            residual_stream,
            branch_norm_weight=self.post_attention_norm.weight,
            branch_coefficient=self.post_attention_residual.branch_coefficient,
            residual_coefficient=self.post_attention_residual.residual_coefficient,
            next_norm_weight=self.ffn_norm.weight,
            eps=self.post_attention_norm.eps,
        )
        feed_forward = self.feed_forward
        routed = shared_norm_weight = shared_rows = None
        if isinstance(feed_forward, ErgoMoEFeedForward):
            routed, shared_rows = feed_forward.slice_parts(
                ffn_input,
                partial,
                slices.own_rows(num_rows),
                aside=slices if _DECODE_SLICES == 2 else None,
            )
            shared_norm_weight = feed_forward.shared_expert_output_norm.scale
        else:
            feed_forward.partial_into(ffn_input, partial)
        return slices.reduce_norm_gather(
            num_rows,
            residual_stream,
            routed=routed,
            shared_norm_weight=shared_norm_weight,
            shared_rows=shared_rows,
            branch_norm_weight=self.post_ffn_norm.weight,
            branch_coefficient=self.post_ffn_residual.branch_coefficient,
            residual_coefficient=self.post_ffn_residual.residual_coefficient,
            next_norm_weight=next_norm.weight,
            eps=self.post_ffn_norm.eps,
        )


# Each removes small ATen / Triton launches from the decode graph and is
# bit-identical to the path it replaces by construction. All off unless asked
# for.
#
# Normalize q and k heads straight from the strided QKV output in one launch
# (replaces 2 `.contiguous()` copies and 2 norm launches per attention layer).
_FUSE_QK_NORM = envs.SGLANG_ERGO_FUSE_QK_NORM.get()
# Decode and target verify on trtllm_mha fuse q/k norm, window RoPE and the
# per-layer K/V store. The backend also selects whether to quantize Q.
_FUSE_QK_NORM_ROPE_KV = envs.SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV.get()
# EXTEND uses a token-major launch with ROWS tokens per program. It requires
# power-of-two counts of Q and KV heads per rank.
_PREFILL_QK_ROPE_KV = envs.SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV.get()
if _PREFILL_QK_ROPE_KV not in (0, 5):
    raise ValueError(
        f"SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV={_PREFILL_QK_ROPE_KV}: expected 0 or 5"
    )
_PREFILL_QK_ROPE_KV_ROWS = max(1, envs.SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV_ROWS.get())


class ErgoAttention(nn.Module):
    """QK-normed attention: local layers are windowed with RoPE, every
    `global_attention_every_n_layers`-th layer is full-causal without positions."""

    _prefill_qk_rope_kv_logged = False

    def __init__(self, config: ErgoConfig, *, layer_id: int, prefix: str) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        is_local = (layer_id + 1) % config.global_attention_every_n_layers != 0
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            prefix=add_prefix("wqkv", prefix),
            parallel_group="attn_tp",
        )
        # The token-major verify plan is tuned for one KV head per rank.
        self._verify_rows = (
            get_memory().swa_kv_cache_dtype == "bf16"
            and self.head_dim == 128
            and self.wqkv.num_kv_heads == 1
            and self.wqkv.num_heads & (self.wqkv.num_heads - 1) == 0
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("wo", prefix),
            parallel_group="attn_tp",
            use_dp_attention_reduce=True,
        )
        self.q_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.rotary_emb = (
            get_rope(
                config.head_dim,
                rotary_dim=config.head_dim,
                max_position=config.max_position_embeddings,
                base=config.rope_theta,
                is_neox_style=False,
            )
            if is_local
            else None
        )
        softmax_scale = config.head_dim**-0.5
        if not is_local and config.global_attention_scale is not None:
            softmax_scale *= config.global_attention_scale
        self.attn = RadixAttention(
            self.wqkv.num_heads,
            config.head_dim,
            softmax_scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=config.local_attention_window - 1 if is_local else -1,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
        partial_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """`partial_out`: write `wo`'s TP-partial output there, unreduced."""
        if seq_shard is not None:
            # This rank's rows in, this rank's rows of the output out; the
            # heads in between see every token.
            qkv = seq_shard.gather_linear(self.wqkv, hidden_states)[
                : seq_shard.num_tokens
            ]
        else:
            # An idle DP rank runs an empty batch, which RoPE cannot reshape. Every
            # rank of its attention TP group is idle with it, so none waits on `wo`.
            if hidden_states.shape[0] == 0:
                return hidden_states
            qkv, _ = self.wqkv(hidden_states)
        q_size = self.wqkv.q_proj_shard_size
        kv_size = self.wqkv.kv_proj_shard_size
        if (
            _PREFILL_QK_ROPE_KV
            and forward_batch.forward_mode == ForwardMode.EXTEND
            # A breakable prefill graph runs attention (and its K/V store of the
            # real rows) eagerly between captured segments; the fused store would
            # run in the captured segment over the bucket's padded rows.
            and not is_in_breakable_cuda_graph()
        ):
            q = self._prefill_norm_rope_store_kv(qkv, positions, forward_batch)
            if q is not None:
                attention_output = self.attn(
                    q, None, None, forward_batch, save_kv_cache=False
                )
                if seq_shard is not None:
                    return seq_shard.row_parallel(self.wo, attention_output)
                output, _ = self.wo(attention_output)
                return output
        if _FUSE_QK_NORM_ROPE_KV:
            q = self._norm_rope_store_kv(qkv, positions, forward_batch)
            if q is not None:
                attention_output = self.attn(
                    q, None, None, forward_batch, save_kv_cache=False
                )
                return self._project_out(attention_output, partial_out)
        if _FUSE_QK_NORM:
            q, k = fused_qk_rmsnorm_from_qkv(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                self.q_norm.eps,
                q_size=q_size,
                k_size=kv_size,
                head_dim=self.head_dim,
            )
            v = qkv[:, q_size + kv_size :]
        else:
            q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
            q = self._norm_heads(q, self.q_norm)
            k = self._norm_heads(k, self.k_norm)
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        attention_output = self.attn(q, k, v, forward_batch)
        if seq_shard is not None:
            return seq_shard.row_parallel(self.wo, attention_output)
        return self._project_out(attention_output, partial_out)

    def _project_out(
        self, attention_output: torch.Tensor, partial_out: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if partial_out is None:
            output, _ = self.wo(attention_output)
            return output
        self.wo(attention_output, skip_all_reduce=True, output_tensor=partial_out)
        return partial_out

    def _fused_kv_write_target(self, forward_batch: ForwardBatch, extend: bool = False):
        """The backend's fused K/V store target for this layer, or None when it has
        none for this pass or the layer's RoPE is not the fused kernels' (GPT-J
        pairs, full-width rotation, fp32 table, as
        apply_rope_with_cos_sin_cache_inplace). `extend`: for an EXTEND pass
        (SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV)."""
        rope = self.rotary_emb
        if rope is not None and not (
            type(rope) is RotaryEmbedding
            and not rope.is_neox_style
            and not rope.use_fallback_kernel
            and rope.rotary_dim == self.head_dim
            and rope.cos_sin_cache.dtype == torch.float32
            and not rope._force_native
        ):
            return None
        fused_kv_write_target = getattr(
            get_attn_backend(), "fused_kv_write_target", None
        )
        if fused_kv_write_target is None:
            return None
        if extend:
            return fused_kv_write_target(self.attn, forward_batch, extend=True)
        return fused_kv_write_target(self.attn, forward_batch)

    def _prefill_norm_rope_store_kv(
        self, qkv: torch.Tensor, positions: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        """Token-major `_norm_rope_store_kv` for EXTEND when the backend and
        head layout support it."""
        target = self._fused_kv_write_target(forward_batch, extend=True)
        qs = self.wqkv.q_proj_shard_size
        kvs = self.wqkv.kv_proj_shard_size
        rope = self.rotary_emb
        if (
            target is None
            or qkv.dtype != torch.bfloat16
            or self.head_dim != 128
            or kvs % self.head_dim
            or (kvs // self.head_dim) & (kvs // self.head_dim - 1)
            or (qs // self.head_dim) & (qs // self.head_dim - 1)
            or target.cache_loc.shape != (qkv.shape[0],)
            or (
                rope is not None
                and not (
                    positions.shape == (qkv.shape[0],) and positions.stride(0) == 1
                )
            )
        ):
            return None
        from sglang.kernels.ops.layernorm.fused_qk_rope_kv_rows import (
            fused_qk_rope_kv_rows,
        )

        if not ErgoAttention._prefill_qk_rope_kv_logged:
            # Once per process: the P log shows the fused extend path was taken.
            ErgoAttention._prefill_qk_rope_kv_logged = True
            logger.info(
                "Ergo prefill q/k norm + RoPE + K/V store: one token-major launch "
                "(SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV=5), %d q / %d kv heads, %d rows, "
                "FP8 Q %s",
                qs // self.head_dim,
                kvs // self.head_dim,
                _PREFILL_QK_ROPE_KV_ROWS,
                target.quantize_q,
            )
        return fused_qk_rope_kv_rows(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.eps,
            q_size=qs,
            k_size=kvs,
            head_dim=self.head_dim,
            k_cache=target.k_cache,
            v_cache=target.v_cache,
            cache_loc=target.cache_loc.contiguous(),
            k_scale=target.k_scale,
            v_scale=target.v_scale,
            positions=positions if rope is not None else None,
            cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
            rows=_PREFILL_QK_ROPE_KV_ROWS,
            quantize_q=target.quantize_q,
        )

    def _norm_rope_store_kv(
        self, qkv: torch.Tensor, positions: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        """Return normed and rotated Q with K/V already in the layer's cache,
        or None when the backend has no fused store target."""
        rope = self.rotary_emb
        target = self._fused_kv_write_target(forward_batch)
        if target is None:
            return None
        producer = fused_qk_rmsnorm_rope_kv_from_qkv
        if self._verify_rows and qkv.shape[0] >= 128 and qkv.dtype == torch.bfloat16:
            from sglang.kernels.ops.layernorm.fused_qk_rope_kv_rows import (
                fused_qk_rope_kv_rows,
            )

            producer = fused_qk_rope_kv_rows
        return producer(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.eps,
            q_size=self.wqkv.q_proj_shard_size,
            k_size=self.wqkv.kv_proj_shard_size,
            head_dim=self.head_dim,
            k_cache=target.k_cache,
            v_cache=target.v_cache,
            cache_loc=target.cache_loc,
            k_scale=target.k_scale,
            v_scale=target.v_scale,
            positions=positions if rope is not None else None,
            cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
            quantize_q=target.quantize_q,
        )

    def _norm_heads(self, heads: torch.Tensor, norm: ErgoRMSNorm) -> torch.Tensor:
        """RMS-normalize each head of [num_tokens, num_heads * head_dim]."""
        # The kernel needs contiguous rows; q/k/v are strided slices of one
        # projection output.
        head_rows = heads.contiguous().view(-1, self.head_dim)
        return _rms_norm_rows_(head_rows, norm.weight, norm.eps).view(heads.shape)


class ErgoSwiGLUFeedForward(nn.Module):
    """Feed-forward of dense models."""

    def __init__(self, config: ErgoConfig, *, prefix: str) -> None:
        super().__init__()
        self.up_gate = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            prefix=add_prefix("up_gate", prefix),
            parallel_group="attn_tp",
        )
        self.down = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("down", prefix),
            parallel_group="attn_tp",
            use_dp_attention_reduce=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> torch.Tensor:
        if seq_shard is not None:
            up_gate = seq_shard.gather_linear(self.up_gate, hidden_states)
            up, gate = up_gate.chunk(2, dim=-1)
            return seq_shard.row_parallel(self.down, up * F.silu(gate))
        up_gate, _ = self.up_gate(hidden_states)
        up, gate = up_gate.chunk(2, dim=-1)
        output, _ = self.down(up * F.silu(gate))
        return output


class ErgoReluSquaredFeedForward(nn.Module):
    """Feed-forward of the leading dense blocks of MoE models."""

    def __init__(self, config: ErgoConfig, *, prefix: str) -> None:
        super().__init__()
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            prefix=add_prefix("up", prefix),
            parallel_group="attn_tp",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("down", prefix),
            parallel_group="attn_tp",
            use_dp_attention_reduce=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> torch.Tensor:
        if seq_shard is not None:
            up = seq_shard.gather_linear(self.up, hidden_states)
            return seq_shard.row_parallel(self.down, relu2(up, fast_math=False))
        up, _ = self.up(hidden_states)
        output, _ = self.down(relu2(up, fast_math=False))
        return output

    def partial_into(self, hidden_states: torch.Tensor, partial: torch.Tensor) -> None:
        """`forward`'s TP-partial output, unreduced, into `partial`."""
        up, _ = self.up(hidden_states)
        self.down(
            relu2(up, fast_math=False), skip_all_reduce=True, output_tensor=partial
        )


class ErgoMoEFeedForward(nn.Module):
    """Sigmoid-routed ReLU-squared experts plus a shared expert. Each expert's
    output is RMS-normalized with its own scale before the weighted sum."""

    def __init__(
        self,
        config: ErgoConfig,
        *,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ) -> None:
        super().__init__()
        # An expert's output is normalized before the ranks' outputs are summed,
        # so an expert cannot be split across TP ranks.
        if get_parallel().moe_tp_size != 1:
            raise ValueError("Ergo MoE requires --ep-size equal to --tp-size")
        hidden_size = config.hidden_size
        num_experts = config.num_experts
        self.rms_norm_eps = config.rms_norm_eps
        self.attn_tp_size = get_parallel().attn_tp_size
        self.attn_tp_rank = get_parallel().attn_tp_rank
        self.allreduce_ep = (
            get_parallel().moe_ep_size > 1 and get_moe_a2a_backend().is_none()
        )
        # In-tree JIT MegaMoE (default: SGLANG_ERGO_MEGAMOE_IMPL=jit); DeepGEMM
        # MegaMoE (SGLANG_ERGO_MEGAMOE_IMPL=deepgemm) is `use_mega_moe` below.
        self.use_megamoe = get_parallel().moe_ep_size > 1 and use_ergo_jit_megamoe()
        if self.allreduce_ep and self.attn_tp_size != get_parallel().moe_ep_size:
            raise ValueError(
                "Ergo all-reduce EP (--moe-a2a-backend none) needs every EP rank "
                "to hold all tokens: use attention TP over the whole EP group "
                "(no attention DP)."
            )
        # DeepGEMM MegaMoE runs dispatch, the experts, their norms and the combine
        # in one kernel (layers/moe/ergo_mega_moe.py).
        self.use_mega_moe = use_ergo_mega_moe()
        self.online_stats = {}
        if self.use_mega_moe:
            check_ergo_mega_moe_parallelism()
        # Static placement (--init-expert-location): physical slots hold logical experts
        # by the map; the router, its bias and the norm scales stay logical.
        expert_map = _ergo_static_expert_map(layer_id)
        num_physical_experts = num_experts if expert_map is None else len(expert_map)
        num_local_experts = num_physical_experts // get_parallel().moe_ep_size
        self.first_local_expert_id = get_parallel().moe_ep_rank * num_local_experts
        self.end_local_expert_id = self.first_local_expert_id + num_local_experts
        self.local_logical_expert_ids = (
            None
            if expert_map is None
            else torch.tensor(
                expert_map[self.first_local_expert_id : self.end_local_expert_id],
                dtype=torch.long,
            )
        )
        self.local_expert_norm_scale_buf: Optional[torch.Tensor] = None
        if expert_map is not None and not self.use_mega_moe:
            raise ValueError(
                "Ergo static expert placement is implemented for the DeepGEMM MegaMoE path only"
            )
        # flashinfer_mxfp4 keeps the dispatcher's global expert ids (its kernel
        # takes the local offset); the route finalizer indexes local experts.
        self.global_topk_ids = (
            get_moe_runner_backend().is_flashinfer_mxfp4()
            and get_parallel().moe_ep_size > 1
        )

        # The trainer routes in fp32 with bf16-rounded router weights. Held in
        # bf16 (lossless for bf16-rounded values): bf16 x bf16 products are exact
        # in fp32, so a tensor-core GEMM with fp32 accumulation computes the same
        # logits as an fp32 GEMM up to summation order.
        self.gate_kernel = nn.Parameter(
            torch.empty(num_experts, hidden_size, dtype=torch.bfloat16)
        )
        self.router_bias = nn.Parameter(torch.empty(num_experts, dtype=torch.float32))
        self.topk_router = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=True,
            scoring_func="sigmoid",
            correction_bias=self.router_bias,
            routed_scaling_factor=config.moe_routed_scaling_factor,
            apply_routed_scaling_factor_on_output=True,
            output_format=TopKOutputFormat.STANDARD,
        )
        keep_experts_in_host = _keeps_experts_in_host_memory(config, layer_id)
        if keep_experts_in_host:
            _validate_host_backed_experts(quant_config, layer_id=layer_id)
        self.quantize_experts_on_load = _quantizes_experts_on_load(quant_config)
        # Experts return one unweighted row per route; `_finalize_routes`
        # normalizes each before the dispatcher sums a token's routes.
        self.experts = FusedMoE(
            num_experts=num_physical_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size,
            layer_id=layer_id,
            quant_config=(
                _as_serialized_mxfp8(quant_config)
                if self.quantize_experts_on_load
                else quant_config
            ),
            prefix=add_prefix("experts", prefix),
            activation="relu2",
            is_gated=False,
            inplace=False,
            no_combine=True,
            no_combine_rows=True,
        )
        # The CPU tensors of the expert stacks kept in host memory, by checkpoint
        # name; `_load_experts` writes those stacks through them.
        self.host_expert_weights: dict[str, torch.Tensor] = {}
        if keep_experts_in_host:
            ep_rank = get_parallel().moe_ep_rank
            for leaf_name, param in (
                ("up_proj", self.experts.w13_weight),
                ("down_proj", self.experts.w2_weight),
            ):
                param.data, self.host_expert_weights[leaf_name] = host_backed_like(
                    param.data,
                    context=f"rank={ep_rank}, layer={layer_id}, stack={leaf_name}",
                )
            self.experts._has_host_backed_weights = True
            # FusedMoE allocated these stacks in GPU memory first. Give that
            # memory back now: left in the allocator's cache, one layer's worth
            # after another fills the GPU while the model is still being built.
            torch.cuda.empty_cache()
        self.expert_output_norm = ErgoNormScale((num_experts, hidden_size))
        self.routed_scaling_factor = config.moe_routed_scaling_factor
        # Decode steps of <= 8 rows on the persistent experts kernel; its own window of expert copies.
        self.persistent_experts: Optional[ErgoPersistentExpertsWeights] = None
        if (
            self.allreduce_ep
            and not self.use_mega_moe
            and isinstance(self.experts.quant_method, Mxfp4MoEMethod)
            and ergo_persistent_experts_supported(
                hidden_size=hidden_size,
                intermediate_size=config.moe_intermediate_size,
                num_experts=num_experts,
                top_k=config.num_experts_per_tok,
                ep_size=get_parallel().moe_ep_size,
            )
        ):
            self.persistent_experts = ErgoPersistentExpertsWeights(
                rank=get_parallel().moe_ep_rank,
                windows=envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_WINDOWS.get(),
            )
        # Sharded along the intermediate dim, the attention TP group reduces the
        # output before it is normalized; otherwise every rank holds it whole.
        shard_shared_expert = (
            get_parallel().enable_shared_experts_attn_tp and self.attn_tp_size > 1
        )
        self.shard_shared_expert = shard_shared_expert
        shared_parallel_group = "attn_tp" if shard_shared_expert else "replicated"
        self.shared_up_proj = ColumnParallelLinear(
            hidden_size,
            config.shared_intermediate_size,
            bias=False,
            prefix=add_prefix("shared_up_proj", prefix),
            parallel_group=shared_parallel_group,
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,
            prefix=add_prefix("shared_down_proj", prefix),
            parallel_group=shared_parallel_group,
            use_dp_attention_reduce=shard_shared_expert,
        )
        # The whole shared expert too, [out, in], for this rank's rows of a
        # sequence-parallel extend; None unless that knob is on.
        replicate = shard_shared_expert and _PREFILL_REPLICATED_SHARED_EXPERT
        dtype = self.shared_up_proj.weight.dtype
        shared_size = config.shared_intermediate_size
        self.register_buffer(
            "prefill_shared_up",
            torch.empty(shared_size, hidden_size, dtype=dtype) if replicate else None,
            persistent=False,
        )
        self.register_buffer(
            "prefill_shared_down",
            torch.empty(hidden_size, shared_size, dtype=dtype) if replicate else None,
            persistent=False,
        )
        self.shared_expert_output_norm = ErgoNormScale((hidden_size,))

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> torch.Tensor:
        if seq_shard is not None:
            return self._seq_parallel_forward(hidden_states, seq_shard)
        shared, routed = self.forward_parts(hidden_states, forward_batch)
        return fused_rmsnorm(
            shared,
            self.shared_expert_output_norm.scale,
            self.rms_norm_eps,
            residual=routed,
        ).to(hidden_states.dtype)

    def forward_parts(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The shared expert's output before its norm and the routed experts'
        sum, both [num_tokens, hidden]; `forward` is the norm of the first plus
        the second."""
        # Preserve prefill reduction order and avoid doubling large messages.
        # MegaMoE returns the routed rows already gathered, so the shared expert
        # reduces on its own.
        combine_shared = (
            self.shard_shared_expert
            and not self.use_mega_moe
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
            )
        )
        shared, _ = self.shared_up_proj(hidden_states)
        shared, _ = self.shared_down_proj(
            relu2(shared, fast_math=False), skip_all_reduce=combine_shared
        )
        if self.use_mega_moe:
            routed = forward_ergo_mega_moe(self, hidden_states)
        elif self.allreduce_ep and self._use_persistent_experts(
            hidden_states, forward_batch
        ):
            routed, shared_sum = forward_ergo_persistent_experts(
                weights=self.persistent_experts,
                hidden_states=hidden_states,
                router_logits=self.compute_router_logits(hidden_states),
                router_bias=self.router_bias,
                shared_partial=shared if combine_shared else None,
                routed_scaling_factor=self.routed_scaling_factor,
                eps=self.rms_norm_eps,
            )
            if combine_shared:
                shared = shared_sum
        elif self.allreduce_ep:
            routed = self._routed_experts(hidden_states)
            shared, routed = self._reduce_allreduce_ep(
                shared, routed, combine_shared=combine_shared
            )
        elif self.use_megamoe:
            shared, routed = self._forward_megamoe_or_fallback(
                hidden_states,
                shared,
                forward_batch,
                combine_shared=combine_shared,
            )
        elif self.attn_tp_size == 1:
            routed = self._routed_experts(hidden_states)
        else:
            # Every rank of an attention TP group holds the same tokens, so each
            # routes an equal slice of them and the group gathers the slices.
            num_tokens = hidden_states.shape[0]
            slice_size = -(-num_tokens // self.attn_tp_size)
            first_token = self.attn_tp_rank * slice_size
            routed_slice = self._routed_experts(
                hidden_states[first_token : first_token + slice_size]
            )
            shared, routed = self._gather_routed_slices(
                shared,
                routed_slice,
                num_tokens=num_tokens,
                slice_size=slice_size,
                first_token=first_token,
                combine_shared=combine_shared,
            )
        return shared, routed

    def _use_persistent_experts(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> bool:
        if self.persistent_experts is None or not 1 <= hidden_states.shape[0] <= 8:
            return False
        mode = forward_batch.forward_mode
        return mode.is_decode() or mode.is_target_verify()

    def allocate_mega_moe_buffer(self):
        """MegaMoE's symmetric buffer, created before the KV cache is sized
        (`allocate_mega_moe_buffers`); None without MegaMoE."""
        return allocate_ergo_mega_moe_buffer(self)

    def takes_mxfp8_rows(self) -> bool:
        """Whether `seq_parallel_parts` may take its input already in MXFP8: the
        whole shared expert runs on this rank's rows with MXFP8 weights."""
        return (
            _P_DENSE_MXFP8_FUSED
            and not self.shard_shared_expert
            and isinstance(self.shared_up_proj.quant_method, _ErgoMxfp8LinearMethod)
        )

    def _seq_parallel_forward(
        self, hidden_states: torch.Tensor, seq_shard: _SeqShard
    ) -> torch.Tensor:
        """`forward` of this rank's rows of a sequence-parallel extend pass."""
        shared, routed = self.seq_parallel_parts(hidden_states, seq_shard)
        return fused_rmsnorm(
            shared,
            self.shared_expert_output_norm.scale,
            self.rms_norm_eps,
            residual=routed,
        ).to(hidden_states.dtype)

    def seq_parallel_parts(
        self,
        hidden_states: torch.Tensor,
        seq_shard: _SeqShard,
        mxfp8_rows: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`forward_parts` of this rank's rows of a sequence-parallel extend pass;
        `mxfp8_rows` are `hidden_states` in MXFP8 when `takes_mxfp8_rows`."""
        replicated_shared = self.prefill_shared_up is not None
        all_rows = (
            seq_shard.gather(hidden_states)
            if (self.shard_shared_expert and not replicated_shared) or self.allreduce_ep
            else None
        )
        if replicated_shared:
            # The whole shared expert on this rank's rows: nothing to gather or
            # reduce.
            shared = F.linear(
                relu2(F.linear(hidden_states, self.prefill_shared_up), fast_math=False),
                self.prefill_shared_down,
            )
        elif self.shard_shared_expert:
            # Sharded along the intermediate dim, the shared expert sees every
            # token and its partial sums are reduce-scattered onto the rows.
            shared, _ = self.shared_up_proj(all_rows)
            shared = seq_shard.row_parallel(
                self.shared_down_proj, relu2(shared, fast_math=False)
            )
        else:
            if mxfp8_rows is None:
                shared, _ = self.shared_up_proj(hidden_states)
            else:
                shared = _mxfp8_gemm(*mxfp8_rows, self.shared_up_proj)
            if _P_DENSE_MXFP8_FUSED and isinstance(
                self.shared_down_proj.quant_method, _ErgoMxfp8LinearMethod
            ):
                shared = _mxfp8_gemm(*relu2_mxfp8(shared), self.shared_down_proj)
            else:
                shared, _ = self.shared_down_proj(relu2(shared, fast_math=False))
        if self.use_mega_moe:
            # This rank's rows in, this rank's rows out: the slice the replicated
            # path routes, with no broadcast of the result.
            routed = forward_ergo_mega_moe_rows(
                self, hidden_states, seq_shard.num_real_rows
            )
        elif self.allreduce_ep:
            # Every rank runs its own experts on every token; the partial sums
            # are reduce-scattered onto the rows instead of all-reduced.
            routed = seq_shard.reduce_scatter(
                self._routed_experts(all_rows[: seq_shard.num_tokens])
            )
        else:
            # Each rank routes its own rows, the slice the replicated path
            # routes, and keeps the result: nothing to gather.
            routed = seq_shard.pad_rows(
                self._routed_experts(hidden_states[: seq_shard.num_real_rows])
            )
        return shared, routed

    def _reduce_allreduce_ep(
        self,
        shared: torch.Tensor,
        routed: torch.Tensor,
        *,
        combine_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        group = get_parallel().attn_tp_group
        num_tokens = routed.shape[0]
        if combine_shared:
            with use_symmetric_memory(group):
                combined = shared.new_empty((2 * num_tokens, shared.shape[-1]))
            pack_shared_routed(combined, shared, routed, 0)
            if num_tokens:
                combined = group.all_reduce(combined)
            return combined[:num_tokens], combined[num_tokens:]
        if num_tokens:
            routed = group.all_reduce(routed)
        return shared, routed

    def _gather_routed_slices(
        self,
        shared: torch.Tensor,
        routed_slice: torch.Tensor,
        *,
        num_tokens: int,
        slice_size: int,
        first_token: int,
        combine_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        group = get_parallel().attn_tp_group
        if combine_shared:
            # Keep shared partials separate until after reduction: RMSNorm
            # is nonlinear, while routed token slices have disjoint owners.
            with use_symmetric_memory(group):
                combined = shared.new_empty((2 * num_tokens, shared.shape[-1]))
            pack_shared_routed(combined, shared, routed_slice, first_token)
            if num_tokens:
                combined = group.all_reduce(combined)
            return combined[:num_tokens], combined[num_tokens:]
        if routed_slice.shape[0] == slice_size:
            padded_slice = routed_slice
        else:
            padded_slice = routed_slice.new_zeros((slice_size, routed_slice.shape[-1]))
            padded_slice[: routed_slice.shape[0]] = routed_slice
        routed = group.all_gather(padded_slice, dim=0)[:num_tokens]
        return shared, routed

    def slice_parts(
        self,
        hidden_states: torch.Tensor,
        partial: torch.Tensor,
        own_rows: slice,
        aside: Optional[DecodeSlices] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """`forward_parts` with the residual stream sliced: the shared expert's
        TP-partial output, unreduced, into `partial`, and the routed experts'
        output of this rank's rows (the slice `_forward_megamoe_or_fallback`
        routes). With `aside`, also this rank's rows of the shared sum, reduced
        on its side stream while MegaMoE runs; else None."""
        shared, _ = self.shared_up_proj(hidden_states)
        self.shared_down_proj(
            relu2(shared, fast_math=False), skip_all_reduce=True, output_tensor=partial
        )
        shared_rows = (
            aside.reduce_aside(hidden_states.shape[0]) if aside is not None else None
        )
        routed = forward_ergo_megamoe(
            self,
            hidden_states[own_rows],
            global_num_tokens=self._megamoe_global_num_tokens(hidden_states.shape[0]),
        )
        if aside is not None:
            aside.join()
        return routed, shared_rows

    def _megamoe_global_num_tokens(self, num_tokens: int) -> Optional[int]:
        if not is_dp_attention_enabled():
            return num_tokens
        dp_counts = get_dp_global_num_tokens()
        if not dp_counts or get_is_capture_mode():
            return None
        return min(
            int(sum(dp_counts)), get_parallel().moe_ep_size * ergo_megamoe_token_cap()
        )

    def uses_megamoe_for_tokens(self, num_tokens: int) -> bool:
        return (
            is_mega_moe_experts_ready(self.experts)
            and -(-num_tokens // self.attn_tp_size) <= ergo_megamoe_token_cap()
        )

    def _forward_megamoe_or_fallback(
        self,
        hidden_states: torch.Tensor,
        shared: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        combine_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = hidden_states.shape[0]
        dp_enabled = is_dp_attention_enabled()
        if not dp_enabled and num_tokens == 0:
            return shared, hidden_states

        max_group_tokens = _max_group_tokens(num_tokens)
        max_slice = -(-max_group_tokens // self.attn_tp_size)
        cap = ergo_megamoe_token_cap()
        if self.uses_megamoe_for_tokens(max_group_tokens):
            global_num_tokens = self._megamoe_global_num_tokens(num_tokens)

            if self.attn_tp_size == 1:
                routed = forward_ergo_megamoe(
                    self, hidden_states, global_num_tokens=global_num_tokens
                )
                return shared, routed

            slice_size = -(-num_tokens // self.attn_tp_size)
            first_token = self.attn_tp_rank * slice_size
            routed_slice = forward_ergo_megamoe(
                self,
                hidden_states[first_token : first_token + slice_size],
                global_num_tokens=global_num_tokens,
            )
            return self._gather_routed_slices(
                shared,
                routed_slice,
                num_tokens=num_tokens,
                slice_size=slice_size,
                first_token=first_token,
                combine_shared=combine_shared,
            )

        if self.attn_tp_size != get_parallel().moe_ep_size:
            raise ValueError(
                f"Ergo MegaMoE per-rank slice ({max_slice} tokens) exceeds "
                f"capacity ({cap}) on ep_rank={get_parallel().moe_ep_rank} with "
                "attention DP enabled (no all-reduce fallback); raise "
                "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK."
            )
        w13_shape = tuple(self.experts.w13_weight.shape)
        w2_shape = tuple(self.experts.w2_weight.shape)
        if len(w13_shape) != 3 or len(w2_shape) != 3:
            raise ValueError(
                "Ergo MegaMoE oversized-prefill fallback requires 3D expert weights "
                f"on ep_rank={get_parallel().moe_ep_rank}; got "
                f"w13_weight.shape={w13_shape}, w2_weight.shape={w2_shape} "
                f"(max_slice={max_slice}, cap={cap})."
            )
        # Fallback routes un-sliced rows; pass the global count so eager callers
        # do not mask with a sharded count (CG leaves it None and uses the slot).
        routed = self._routed_experts(
            hidden_states,
            num_token_non_padded=forward_batch.global_num_token_non_padded,
        )
        return self._reduce_allreduce_ep(shared, routed, combine_shared=combine_shared)

    def _routed_experts(
        self,
        hidden_states: torch.Tensor,
        *,
        num_token_non_padded: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The routed experts' output for these tokens, [num_tokens, hidden].
        num_token_non_padded: the real-row count when it differs from the batch's
        (the oversized MegaMoE fallback routes the whole un-sliced batch)."""
        # DeepEP v2 sizes an extend's receive layout on the host, so a breakable
        # graph runs the routed experts between its captured segments.
        if is_in_breakable_cuda_graph() and get_moe_a2a_backend().is_deepep_v2():
            routed = torch.empty_like(hidden_states)
            self._run_routed_experts_into(hidden_states, routed)
            return routed
        return self._run_routed_experts(
            hidden_states, num_token_non_padded=num_token_non_padded
        )

    @eager_on_graph
    def _run_routed_experts_into(
        self, hidden_states: torch.Tensor, routed: torch.Tensor
    ) -> None:
        # Graph capture and warmup clear the extend flag the dispatcher reads.
        saved_is_extend_in_batch = get_is_extend_in_batch()
        set_is_extend_in_batch(True)
        try:
            routed.copy_(self._run_routed_experts(hidden_states))
        finally:
            set_is_extend_in_batch(saved_is_extend_in_batch)

    def compute_router_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return _router_logits(hidden_states, self.gate_kernel)

    def _run_routed_experts(
        self,
        hidden_states: torch.Tensor,
        *,
        num_token_non_padded: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        router_logits = self.compute_router_logits(hidden_states)
        topk_output = self.topk_router(
            hidden_states,
            router_logits,
            num_token_non_padded=num_token_non_padded,
        )
        dispatcher = self.experts.dispatcher
        dispatch_output = dispatcher.dispatch(
            hidden_states=hidden_states, topk_output=topk_output
        )
        routes = self.experts.run_moe_core(dispatch_output=dispatch_output)
        return dispatcher.combine(
            combine_input=self._finalize_routes(dispatch_output, routes, topk_output)
        )

    def local_expert_norm_scale(self) -> torch.Tensor:
        """This rank's per-slot expert norm scales: [num local slots, hidden]."""
        if self.local_logical_expert_ids is None:
            return self.expert_output_norm.scale[
                self.first_local_expert_id : self.end_local_expert_id
            ]
        return self.local_expert_norm_scale_buf

    def _local_expert_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """The routes' expert ids on this rank as int32, -1 for another rank's."""
        if not self.global_topk_ids:
            return topk_ids.to(torch.int32)
        local = topk_ids.to(torch.int32) - self.first_local_expert_id
        num_local = self.end_local_expert_id - self.first_local_expert_id
        return torch.where((local >= 0) & (local < num_local), local, -1)

    def _finalize_routes(
        self,
        dispatch_output: DispatchOutput,
        routes: Union[CombineInput, PermutedRoutes],
        topk_output: StandardTopKOutput,
    ) -> CombineInput:
        """Normalize and weight each route's expert output, in the layout the
        dispatcher combines."""
        expert_scales = self.local_expert_norm_scale()
        if isinstance(routes, PermutedRoutes):
            # flashinfer_prims_ts (all-reduce EP): rows in the runner's
            # expert-grouped order, indexed per route of the token rows.
            finalized = expert_rmsnorm_permuted_routes(
                routes.hidden_states,
                routes.route_rows,
                routes.route_experts,
                routes.route_weights,
                expert_scales,
                self.rms_norm_eps,
                top_k=routes.top_k,
                num_out_rows=routes.num_out_rows,
            )
            return StandardCombineInput(hidden_states=finalized)
        if isinstance(routes, StandardCombineInput):
            local_topk = dispatch_output.topk_output
            if routes.route_index is not None:
                # Expert-sorted rows + each route's row: only local routes are read.
                return StandardCombineInput(
                    hidden_states=expert_rmsnorm_weighted_sum_indexed(
                        routes.hidden_states,
                        routes.route_index,
                        self._local_expert_ids(local_topk.topk_ids),
                        local_topk.topk_weights.float(),
                        expert_scales,
                        self.rms_norm_eps,
                    )
                )
            # [num_tokens, top_k, hidden].
            return StandardCombineInput(
                hidden_states=expert_rmsnorm_weighted_sum(
                    routes.hidden_states,
                    self._local_expert_ids(local_topk.topk_ids),
                    local_topk.topk_weights.float(),
                    expert_scales,
                    self.rms_norm_eps,
                )
            )
        assert isinstance(routes, DeepEPv2CombineInput)
        if routes.routewise_layout == RoutewiseLayout.TOKEN_TOPK:
            # [num_received_tokens, top_k, hidden]; -1 marks a route to another
            # rank's expert.
            return DeepEPv2CombineInput(
                expert_rmsnorm_weighted_sum(
                    routes.hidden_states,
                    dispatch_output.topk_ids.to(torch.int32),
                    routes.topk_weights.float(),
                    expert_scales,
                    self.rms_norm_eps,
                ),
                routes.topk_weights,
            )
        # [num_route_rows, hidden] in expanded order: expert e's routes run from
        # its aligned start up to psum[e], and the combine skips other rows.
        expert_rmsnorm_masked_inplace(
            routes.hidden_states,
            dispatch_output.psum_num_recv_tokens_per_expert,
            expert_scales,
            self.rms_norm_eps,
            alignment=dispatch_output.expert_alignment,
            token_programs=min(32, max(8, -(-dispatch_output.expected_m // 32))),
            route_weights=routes.topk_weights.float(),
        )
        return DeepEPv2CombineInput(routes.hidden_states, None)


class ErgoRMSNorm(nn.Module):
    """RMSNorm computed and returned in fp32."""

    def __init__(self, normalized_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            hidden_states.float(), self.weight.shape, self.weight, self.eps
        )


class ErgoNormScale(nn.Module):
    """Holds a norm weight under the checkpoint's `<name>.scale`."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(shape, dtype=torch.float32))


class ErgoResidual(nn.Module):
    """Learned variance-preserving blend of a branch into the residual stream."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        self.register_buffer(
            "branch_coefficient",
            torch.empty(hidden_size, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "residual_coefficient",
            torch.empty(hidden_size, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.branch_coefficient * branch + self.residual_coefficient * residual

    def refresh_coefficients(self) -> None:
        scale = self.scale.data
        sigmoid = torch.sigmoid(scale)
        self.branch_coefficient = sigmoid
        # sqrt(1 - sigmoid^2), rewritten for large scales where it cancels.
        self.residual_coefficient = torch.where(
            scale < 1.0,
            torch.sqrt(1.0 - sigmoid * sigmoid),
            sigmoid * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
        )


_SHARED_EXPERT_WEIGHT_SUFFIXES = (".shared_up_proj.weight", ".shared_down_proj.weight")


def _make_feed_forward(
    config: ErgoConfig,
    *,
    layer_id: int,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
) -> nn.Module:
    if not config.num_experts:
        return ErgoSwiGLUFeedForward(config, prefix=prefix)
    if layer_id < config.num_dense_blocks:
        return ErgoReluSquaredFeedForward(config, prefix=prefix)
    return ErgoMoEFeedForward(
        config, layer_id=layer_id, quant_config=quant_config, prefix=prefix
    )


def _keeps_experts_in_host_memory(config: ErgoConfig, layer_id: int) -> bool:
    """Whether this MoE layer's routed experts live in page-locked host memory
    (`SGLANG_ERGO_GPU_EXPERT_LAYERS`), for models whose experts do not fit in
    GPU memory. The scales and every other weight stay in GPU memory."""
    num_gpu_layers = envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.get()
    if num_gpu_layers is None:
        return False
    return layer_id - config.num_dense_blocks >= num_gpu_layers


def _validate_host_backed_experts(
    quant_config: Optional[QuantizationConfig], *, layer_id: int
) -> None:
    """Reject quantization/runner combinations whose post-load hooks repack or
    reallocate expert weights onto the GPU."""
    rank = get_parallel().moe_ep_rank
    backend = get_moe_runner_backend()
    if not backend.is_deep_gemm():
        raise ValueError(
            f"Host-backed Ergo experts (rank={rank}, layer={layer_id}) require "
            "--moe-runner-backend deep_gemm so post-load hooks preserve host "
            f"weight pointers; got {backend.value!r}."
        )
    a2a_backend = get_moe_a2a_backend()
    if a2a_backend.is_flashinfer_megamoe():
        raise ValueError(
            f"Host-backed Ergo experts (rank={rank}, layer={layer_id}) do not "
            f"support --moe-a2a-backend {a2a_backend.value!r}."
        )
    if quant_config is None:
        return
    if isinstance(quant_config, Fp8Config) and quant_config.use_mxfp8:
        return
    if isinstance(quant_config, Mxfp4Config):
        if quant_config.is_checkpoint_mxfp4_serialized:
            return
        raise ValueError(
            f"Host-backed Ergo experts (rank={rank}, layer={layer_id}) do not "
            "support online MXFP4 quantization (--quantization mxfp4 on a "
            "BF16 checkpoint repacks weights onto GPU after loading); use a "
            "static pre-quantized MXFP4 checkpoint with DeepGEMM instead."
        )
    raise ValueError(
        f"Host-backed Ergo experts (rank={rank}, layer={layer_id}) only "
        "support BF16, MXFP8, and static MXFP4 checkpoints under DeepGEMM; "
        f"got {type(quant_config).__name__}."
    )


def _quantizes_experts_on_load(quant_config: Optional[QuantizationConfig]) -> bool:
    """Online MXFP8 under DeepGEMM (grouped GEMM or MegaMoE) or Prims-TS, which
    take the canonical FP8 data and UE8M0 scales `_load_experts` writes (each
    re-lays them out after loading); other runners quantize with their own
    kernels."""
    return (
        isinstance(quant_config, Fp8Config)
        and quant_config.use_mxfp8
        and not quant_config.is_checkpoint_fp8_serialized
        and (
            get_moe_runner_backend().is_deep_gemm()
            or get_moe_runner_backend().is_flashinfer_prims_ts()
            or use_ergo_mega_moe()
        )
    )


def _as_serialized_mxfp8(quant_config: Fp8Config) -> Fp8Config:
    """Experts allocated as for an MXFP8 checkpoint and quantized slab by slab in
    `_load_experts`: a TP8 rank's BF16 experts do not fit beside the rest."""
    serialized = copy.copy(quant_config)
    serialized.is_checkpoint_fp8_serialized = True
    return serialized


def _blend_branch(
    branch: torch.Tensor,
    residual_stream: torch.Tensor,
    *,
    branch_norm: ErgoRMSNorm,
    blend: ErgoResidual,
    next_norm: ErgoRMSNorm,
    mxfp8: bool = False,
    store_next: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple]]:
    """Blend the normed `branch` into the fp32 residual stream. Returns the new
    residual stream, `next_norm` of it in the branch's dtype (None without
    `store_next`) and, with `mxfp8`, the latter as MXFP8 `(q, scale)`, else None."""
    # An idle DP rank has no rows, and the kernel cannot launch an empty grid.
    if branch.shape[0] == 0:
        residual_stream = blend(branch_norm(branch), residual_stream)
        return residual_stream, next_norm(residual_stream).to(branch.dtype), None
    out = ergo_norm_residual_norm(
        branch,
        residual_stream,
        branch_norm_weight=branch_norm.weight,
        branch_coefficient=blend.branch_coefficient,
        residual_coefficient=blend.residual_coefficient,
        next_norm_weight=next_norm.weight,
        eps=branch_norm.eps,
        mxfp8=mxfp8,
        store_next=store_next,
    )
    return out if mxfp8 else (*out, None)


def _rms_norm_rows_(
    rows: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """RMS-normalize contiguous [num_rows, size] rows in place, computed in fp32
    and stored in the rows' dtype."""
    # An idle DP rank has no rows, and the kernel cannot launch an empty grid.
    if rows.shape[0] == 0:
        return rows
    return fused_rmsnorm(rows, weight, eps, inplace=True)


def _checkpoint_weight_names(model: nn.Module) -> set[str]:
    names = set()
    for name, _ in model.named_parameters():
        if ".experts." in name:
            continue
        if name.endswith(_SHARED_EXPERT_WEIGHT_SUFFIXES):
            name = name.removesuffix(".weight")
        names.add(name)
    for name, module in model.named_modules():
        if isinstance(module, ErgoMoEFeedForward):
            names |= {f"{name}.{leaf}" for leaf in _expert_stack_params(module)}
    return names


def _expert_stack_params(module: ErgoMoEFeedForward) -> dict[str, nn.Parameter]:
    experts = module.experts
    params = {"up_proj": experts.w13_weight, "down_proj": experts.w2_weight}
    # Online MXFP8 allocates packed buffers but derives scales from BF16 slabs.
    if not module.quantize_experts_on_load and _is_quantized_stack(experts.w13_weight):
        if isinstance(experts.quant_method, Fp8MoEMethod):
            params |= {
                "up_proj_scale": experts.w13_weight_scale_inv,
                "down_proj_scale": experts.w2_weight_scale_inv,
            }
        elif isinstance(experts.quant_method, Mxfp4MoEMethod):
            params |= {
                "up_proj_scale": experts.w13_weight_scale,
                "down_proj_scale": experts.w2_weight_scale,
            }
        else:
            raise ValueError(
                f"Unsupported Ergo expert quantization: {type(experts.quant_method).__name__}"
            )
    return params


def _is_quantized_stack(param: torch.Tensor) -> bool:
    """MXFP8 (e4m3) and packed MXFP4 (two e2m1 per uint8) take a byte per element."""
    return param.element_size() == 1


def _load_checkpoint_weight(
    module: nn.Module, *, leaf_name: str, weight: torch.Tensor
) -> None:
    if isinstance(module, QKVParallelLinear):
        num_q_rows = module.total_num_heads * module.head_size
        num_kv_rows = module.total_num_kv_heads * module.head_size
        q, k, v = weight.split([num_q_rows, num_kv_rows, num_kv_rows], dim=0)
        for shard_id, shard in (("q", q), ("k", k), ("v", v)):
            module.weight_loader(module.weight, shard, shard_id)
    elif isinstance(module, MergedColumnParallelLinear):
        for shard_id, shard in enumerate(weight.chunk(2, dim=0)):
            module.weight_loader(module.weight, shard, shard_id)
    elif isinstance(
        module,
        (ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding),
    ):
        module.weight_loader(module.weight, weight)
    elif leaf_name in ("shared_up_proj", "shared_down_proj"):
        # [in, out] in the checkpoint.
        linear = getattr(module, leaf_name)
        linear.weight_loader(linear.weight, weight.t())
        replicated = (
            module.prefill_shared_up
            if leaf_name == "shared_up_proj"
            else module.prefill_shared_down
        )
        if replicated is not None:
            replicated.copy_(weight.t())
    elif leaf_name == "gate_kernel":
        # [hidden, num_experts] in the checkpoint.
        module.gate_kernel.data.copy_(weight.t().to(torch.bfloat16))
    else:
        param = getattr(module, leaf_name)
        if param.shape != weight.shape:
            raise ValueError(
                f"Ergo weight {leaf_name} has shape {tuple(weight.shape)}, "
                f"expected {tuple(param.shape)}"
            )
        param.data.copy_(weight)


def _split_expert_slab_name(checkpoint_name: str) -> tuple[str, int]:
    """`<stack>[first:end]` names experts [first, end) of an expert stack;
    returns the stack's name and `first` (0 for any other name)."""
    slab = re.fullmatch(r"(.+)\[(\d+):\d+\]", checkpoint_name)
    if slab is None:
        return checkpoint_name, 0
    return slab.group(1), int(slab.group(2))


def _load_experts(
    module: ErgoMoEFeedForward,
    *,
    leaf_name: str,
    experts: torch.Tensor,
    first_expert_id: int,
) -> int:
    """Copy the experts of this rank out of `experts`, which holds experts
    `first_expert_id` onwards. BF16 stacks are [experts, in, out]; packed
    weights and scales already have the input dimension last.
    Returns how many local experts were copied.

    Other ranks' experts are never read, which matters for memory-mapped
    checkpoints."""
    param = _expert_stack_params(module)[leaf_name]
    # A host-backed stack is written through its CPU tensor.
    stack = module.host_expert_weights.get(leaf_name, param.data)
    if not module.quantize_experts_on_load and experts.dtype != param.dtype:
        raise ValueError(
            f"Ergo expert stack {leaf_name} is {experts.dtype}, expected {param.dtype}"
        )
    if module.local_logical_expert_ids is not None:
        return _load_experts_by_map(
            module, param, stack, leaf_name=leaf_name, experts=experts,
            first_expert_id=first_expert_id,
        )
    first_id = max(first_expert_id, module.first_local_expert_id)
    end_id = min(first_expert_id + experts.shape[0], module.end_local_expert_id)
    if first_id >= end_id:
        return 0
    local_slice = slice(
        first_id - module.first_local_expert_id, end_id - module.first_local_expert_id
    )
    source_slice = slice(first_id - first_expert_id, end_id - first_expert_id)
    local_experts = experts[source_slice]
    # Packed weights and UE8M0 scales already store the input dimension last.
    if module.quantize_experts_on_load or not _is_quantized_stack(param):
        local_experts = local_experts.transpose(1, 2)
    if not module.quantize_experts_on_load:
        stack[local_slice].copy_(local_experts)
        return end_id - first_id
    scale = (
        module.experts.w13_weight_scale_inv
        if leaf_name == "up_proj"
        else module.experts.w2_weight_scale_inv
    )
    # Rounded to the experts' dtype first, as the copy into a BF16 stack would.
    local_experts = local_experts.to(
        param.device, module.experts.params_dtype
    ).contiguous()
    qweight, scale_u8 = mxfp8_group_quantize(
        local_experts.view(-1, local_experts.shape[-1])
    )
    stack[local_slice].copy_(qweight.view(local_experts.shape))
    scale.data[local_slice].copy_(scale_u8.view(scale.data[local_slice].shape))
    return end_id - first_id


def _load_experts_by_map(
    module: ErgoMoEFeedForward,
    param: torch.Tensor,
    stack: torch.Tensor,
    *,
    leaf_name: str,
    experts: torch.Tensor,
    first_expert_id: int,
) -> int:
    """`_load_experts` under a static placement: local slot j gets logical expert
    `local_logical_expert_ids[j]` when `experts` holds it. Returns the slots filled."""
    # The id table lives on the model device; the checkpoint slab may be on the CPU.
    ids = module.local_logical_expert_ids.to(experts.device)
    held = (ids >= first_expert_id) & (ids < first_expert_id + experts.shape[0])
    slots = held.nonzero().flatten()
    if slots.numel() == 0:
        return 0
    local_experts = experts[ids[slots] - first_expert_id]
    if module.quantize_experts_on_load or not _is_quantized_stack(param):
        local_experts = local_experts.transpose(1, 2)
    if not module.quantize_experts_on_load:
        stack.index_copy_(
            0, slots.to(stack.device), local_experts.to(stack.device, stack.dtype)
        )
        return slots.numel()
    scale = (
        module.experts.w13_weight_scale_inv
        if leaf_name == "up_proj"
        else module.experts.w2_weight_scale_inv
    )
    local_experts = local_experts.to(
        param.device, module.experts.params_dtype
    ).contiguous()
    qweight, scale_u8 = mxfp8_group_quantize(
        local_experts.view(-1, local_experts.shape[-1])
    )
    stack.index_copy_(0, slots.to(stack.device), qweight.view(local_experts.shape).to(stack.device))
    scale.data.index_copy_(
        0, slots.to(scale.device), scale_u8.view((slots.numel(),) + tuple(scale.data.shape[1:]))
    )
    return slots.numel()


EntryClass = ErgoForCausalLM
