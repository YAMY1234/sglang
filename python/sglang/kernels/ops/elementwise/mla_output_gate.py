"""CUDA JIT K3 MLA output gate: out = x * sigmoid(gate) in one kernel."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils import is_npu

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_THREADS: int = 256
_is_npu = is_npu()
logger = logging.getLogger(__name__)

# K31PF_MLAGATE2=1 (default off): the wide kernel (_WIDE_VEC bf16 per access, _WIDE_UNROLL accesses
# per thread), same per-element math, so the output is bitwise the stock kernel's.
_K31PF_MLAGATE2_ENV = "K31PF_MLAGATE2"
_WIDE_THREADS, _WIDE_VEC, _WIDE_UNROLL = 256, 8, 2


def _k31pf_mlagate2() -> bool:
    v = os.environ.get(_K31PF_MLAGATE2_ENV, "")
    if v not in ("", "0", "1"):
        raise ValueError(f"{_K31PF_MLAGATE2_ENV}={v!r}: use 0 or 1")
    return v == "1"


K31PF_MLAGATE2 = _k31pf_mlagate2()
_wide_noted = False


@cache_once
def _jit_mla_output_gate_module() -> Module:
    args = make_cpp_args(_THREADS, is_arch_support_pdl())
    return load_jit(
        "kimi_k3_mla_output_gate_" + str(_THREADS),
        *args,
        cuda_files=["kimi_k3/mla_output_gate.cuh"],
        cuda_wrappers=[("run", f"MlaOutputGateKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _jit_mla_output_gate_wide_module(threads: int, vec: int, unroll: int) -> Module:
    args = make_cpp_args(threads, vec, unroll, is_arch_support_pdl())
    return load_jit(
        f"kimi_k3_mla_output_gate_wide_{threads}_{vec}_{unroll}",
        *args,
        cuda_files=["kimi_k3/mla_output_gate.cuh"],
        cuda_wrappers=[("run", f"MlaOutputGateWideKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def covered(x: torch.Tensor, gate: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and gate.is_cuda
        and not _is_npu
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and x.shape == gate.shape
        and x.is_contiguous()
        and gate.is_contiguous()
        and x.numel() % 8 == 0
        and x.numel() > 0
    )


# Not fused_sigmoid_mul: this rounds sigmoid(gate) to bf16 before the multiply.
def kimi_k3_mla_output_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """out = bf16(x * bf16(sigmoid(gate))); double rounding matches the
    unfused torch.sigmoid + mul pair bit-for-bit. Caller checks covered()."""
    out = torch.empty_like(x)
    if K31PF_MLAGATE2 and _wide_ok(x, gate, out, _WIDE_VEC):
        global _wide_noted
        if not _wide_noted:
            _wide_noted = True
            logger.info(
                f"K31PF_MLAGATE2 on: wide MLA output gate ({_WIDE_THREADS} threads, "
                f"{_WIDE_VEC} bf16 x {_WIDE_UNROLL} per thread), first call {tuple(x.shape)}"
            )
        _jit_mla_output_gate_wide_module(_WIDE_THREADS, _WIDE_VEC, _WIDE_UNROLL).run(
            x.view(-1), gate.view(-1), out.view(-1)
        )
    else:
        _jit_mla_output_gate_module().run(x.view(-1), gate.view(-1), out.view(-1))
    return out


def _wide_ok(x: torch.Tensor, gate: torch.Tensor, out: torch.Tensor, vec: int) -> bool:
    return x.numel() % vec == 0 and all(
        t.data_ptr() % (2 * vec) == 0 for t in (x, gate, out)
    )


def kimi_k3_mla_output_gate_wide(
    x: torch.Tensor, gate: torch.Tensor, threads: int, vec: int, unroll: int
) -> torch.Tensor:
    """The K31PF_MLAGATE2 kernel at an explicit shape (tests and microbenchmarks)."""
    out = torch.empty_like(x)
    assert _wide_ok(x, gate, out, vec)
    _jit_mla_output_gate_wide_module(threads, vec, unroll).run(
        x.view(-1), gate.view(-1), out.view(-1)
    )
    return out
