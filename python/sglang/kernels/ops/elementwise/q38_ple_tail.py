"""GLUE9 G8-B: the Qwen4 PLE target-verify tail as one kernel (SGLANG_GLUE9_PLE_TAIL).

Replaces fused_qwen4_gate_reduce -> norm_conv -> fused_qwen4_verify_conv -> residual add ->
the next read's hc_norm with one launch whose outputs are bit-identical to that chain
(source: q38_ple_tail_src.py).
"""
from __future__ import annotations

import hashlib
import os
from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_HC = 4
_HIDDEN = 2560
_ROW = _HC * _HIDDEN
_WIDTH = 4
_DILATION = 3
_STATE = 9


def _source_path() -> str:
    from sglang.kernels.jit.utils.compile.cache import cache_root
    from sglang.kernels.ops.elementwise.q38_ple_tail_src import CUDA_SOURCE

    data = CUDA_SOURCE.encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = cache_root() / "inline-src"
    path = directory / f"q38_ple_tail-{digest}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / f".{path.name}.{os.getpid()}.tmp"
        staged.write_bytes(data)
        os.replace(staged, path)
    return str(path)


@cache_once
def _module():
    return load_jit(
        "q38_ple_tail",
        cuda_files=[_source_path()],
        cuda_wrappers=[("run", "Q38PleTail::run")],
    )


def _bf16_vec(t: torch.Tensor, n: int) -> bool:
    return t.dtype == torch.bfloat16 and t.shape == (n,) and t.is_contiguous()


def can_q38_ple_tail(
    key, query, value, residual, conv_norm_w, hc_norm_w, conv_w,
    state, state_indices, valid, width, dilation, intermediate,
) -> bool:
    rows = residual.shape[0]
    return (
        width == _WIDTH
        and dilation == _DILATION
        and residual.is_cuda
        and rows > 0
        and rows % _WIDTH == 0
        and residual.dtype == torch.bfloat16
        and residual.shape == (rows, _ROW)
        and residual.is_contiguous()
        and all(
            t.dtype == torch.bfloat16 and t.shape == (rows, _HC, _HIDDEN) and t.is_contiguous()
            for t in (key, query)
        )
        and value.dtype == torch.bfloat16
        and value.shape == (rows, _HIDDEN)
        and value.is_contiguous()
        # 32-byte vectors per thread (16 BF16), 16-byte vectors for the gate layout
        and residual.data_ptr() % 32 == 0
        and value.data_ptr() % 32 == 0
        and key.data_ptr() % 16 == 0
        and query.data_ptr() % 16 == 0
        and _bf16_vec(conv_norm_w, _ROW)
        and _bf16_vec(hc_norm_w, _ROW)
        and conv_w.dtype == torch.bfloat16
        and conv_w.shape == (_ROW, 1, 4)
        and conv_w.is_contiguous()
        and conv_w.data_ptr() % 16 == 0
        and conv_norm_w.data_ptr() % 32 == 0
        and hc_norm_w.data_ptr() % 32 == 0
        and state.dtype == torch.bfloat16
        and state.ndim == 3
        and state.shape[1:] == (_ROW, _STATE)
        and state.stride(1) == _STATE
        and state.stride(2) == 1
        and state.stride(0) % 8 == 0
        and state.data_ptr() % 16 == 0
        and state_indices.ndim == 1
        and state_indices.numel() == rows // _WIDTH
        and state_indices.dtype in (torch.int32, torch.int64)
        and valid.dtype == torch.bool
        and valid.shape == (rows,)
        and valid.is_contiguous()
        and (
            intermediate is None
            or (
                intermediate.dtype == torch.bfloat16
                and intermediate.ndim == 4
                and intermediate.shape[0] >= rows // _WIDTH
                and intermediate.shape[1] >= _WIDTH
                and intermediate.shape[2:] == (_ROW, _STATE)
                and intermediate.stride(2) == _STATE
                and intermediate.stride(3) == 1
                and intermediate.stride(0) % 8 == 0
                and intermediate.stride(1) % 8 == 0
                and intermediate.data_ptr() % 16 == 0
            )
        )
    )


def q38_ple_tail(
    key, query, value, residual, conv_norm_w, hc_norm_w, conv_w,
    state, state_indices, valid, width, dilation, intermediate: Optional[torch.Tensor],
    conv_eps: float, hc_eps: float, probe: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (hidden, normed): residual + the PLE output, and hc_norm(hidden)."""
    rows = residual.shape[0]
    hidden = torch.empty_like(residual)
    normed = torch.empty_like(residual)
    has_intermediate = intermediate is not None
    _module().run(
        key.view(rows, _ROW),
        query.view(rows, _ROW),
        value,
        residual,
        conv_norm_w,
        hc_norm_w,
        conv_w,
        state,
        state_indices,
        valid,
        intermediate if has_intermediate else residual,
        hidden,
        normed,
        state.stride(0),
        state_indices.stride(0),
        intermediate.stride(0) if has_intermediate else 0,
        intermediate.stride(1) if has_intermediate else 0,
        int(has_intermediate),
        int(state_indices.dtype == torch.int64),
        int(probe),
        float(conv_eps),
        float(hc_eps),
    )
    return hidden, normed
