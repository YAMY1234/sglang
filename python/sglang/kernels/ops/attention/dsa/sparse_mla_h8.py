# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Experimental Rubin H8 sparse MLA prefill on SGLang physical token rows.

The attention body is adapted from vLLM's sparse_mla_h8 (source and hashes in
``_sparse_mla_h8/SOURCE.md``). It keeps the same FP8 Q/KV and selected keys, but
changes softmax/P quantization and accumulation relative to trtllm-gen:
numerics changed: needs accuracy run. The served opt-in switch is
``SGLANG_DSA_PREFILL_H8=1`` (default off).
"""

from functools import cache

import torch


@cache
def _compiled(grid: int, topk: int, knobs: tuple):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64

    from ._sparse_mla_h8.kernel import SparseMlaPrefillH8

    kernel = SparseMlaPrefillH8(grid, knobs, topk, physical_rows=True)
    args = (
        Int64(0),
        Int32(1),
        Int64(0),
        Int32(1),
        Int64(0),
        Int32(topk),
        Int64(0),
        Int64(0),
        Float32(1.0),
        Float32(1.0),
        Int32(64),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(1),
        Int32(64),
        Int32(0),
        cuda.CUstream(0),
    )
    return cute.compile(kernel, *args)


def sparse_mla_prefill_h8_physical(
    q8: torch.Tensor,
    kv_rows: torch.Tensor,
    physical_indices: torch.Tensor,
    qk_scale: float,
    pv_scale: float = 1.0,
    *,
    out: torch.Tensor | None = None,
    knobs: tuple = (),
) -> torch.Tensor:
    """Attend over a prefix of valid physical row indices followed by -1.

    Q is contiguous E4M3 [T,96,576], KV is contiguous E4M3 [S,576], and
    indices are int32 [T,K], K=128..2048 in multiples of 64. Values are the
    first 512 KV columns; the final 64 columns participate only in QK.
    Output is BF16 [T,96,512]. No LSE is returned. No tensor is requantized.
    This kernel uses Rubin exclusive 576-column TMEM and cannot run on GB300.
    """
    if q8.device.type != "cuda" or torch.cuda.get_device_capability(q8.device) != (
        10,
        7,
    ):
        raise RuntimeError(
            "H8 sparse MLA requires Rubin SM107 (576-column exclusive TMEM)"
        )
    if (
        q8.dtype != torch.float8_e4m3fn
        or q8.ndim != 3
        or q8.shape[1:] != (96, 576)
        or not q8.is_contiguous()
    ):
        raise ValueError("q8 must be contiguous E4M3 [T,96,576]")
    if (
        kv_rows.dtype != q8.dtype
        or kv_rows.ndim != 2
        or kv_rows.shape[1] != 576
        or not kv_rows.is_contiguous()
    ):
        raise ValueError("kv_rows must be contiguous E4M3 [S,576]")
    t = q8.shape[0]
    if physical_indices.ndim != 2:
        raise ValueError("physical_indices must be int32 [T,K]")
    topk = physical_indices.shape[1]
    if (
        physical_indices.dtype != torch.int32
        or physical_indices.shape[0] < t
        or physical_indices.stride(1) != 1
        or physical_indices.stride(0) % 4
        or physical_indices.data_ptr() % 16
        or topk % 64
        or not 128 <= topk <= 2048
    ):
        raise ValueError(
            "indices require aligned int32 [T,K], K=128..2048 divisible by 64"
        )
    if kv_rows.device != q8.device or physical_indices.device != q8.device:
        raise ValueError("Q, KV and indices must be on the same GPU")
    if out is None:
        out = torch.empty((t, 96, 512), device=q8.device, dtype=torch.bfloat16)
    if (
        out.shape != (t, 96, 512)
        or out.dtype != torch.bfloat16
        or out.device != q8.device
        or not out.is_contiguous()
    ):
        raise ValueError("out must be contiguous BF16 [T,96,512] on the Q device")
    if t == 0:
        return out
    # Only the measured production g3 structure is exposed here. The copied
    # kernel's diagnostic knobs can deliberately produce incorrect results.
    g3 = (0,) * 36 + (3,)
    if knobs and tuple(knobs) != g3:
        raise ValueError("physical H8 supports only g3 knobs")

    import cuda.bindings.driver as cuda
    from cutlass import Float32, Int32, Int64

    grid = min(torch.cuda.get_device_properties(q8.device).multi_processor_count, t)
    fn = _compiled(grid, topk, g3)
    stream = cuda.CUstream(torch.cuda.current_stream(q8.device).cuda_stream)
    # In physical mode tki_count uses bt_cols=KV rows and shift=0 for its
    # prefix-valid count. No request-id or block-table pointer is dereferenced.
    fn(
        Int64(q8.data_ptr()),
        Int32(t),
        Int64(kv_rows.data_ptr()),
        Int32(1),
        Int64(physical_indices.data_ptr()),
        Int32(physical_indices.stride(0)),
        Int64(0),
        Int64(out.data_ptr()),
        Float32(qk_scale * 1.4426950408889634),
        Float32(pv_scale),
        Int32(kv_rows.shape[0]),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(1),
        Int32(kv_rows.shape[0]),
        Int32(0),
        stream,
    )
    return out
