"""DCP decode reduce as one push + combine kernel over a CustomAllReduceV2 push plane.

Every DCP rank holds the attention partials of all heads over its KV shard and
owns ``H / N`` heads of the result: the kernel pushes each peer's heads into its
push slot over NVLink and combines its own heads by LSE weight in place of the
pack + all-to-all + combine sequence. See ``csrc/dsa/dcp_push_combine.cuh``.
"""

from __future__ import annotations

import hashlib
import os
import sys
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.kernels.ops.communication.all_reduce import Communicator

HEAD_DIM = 128
# Push slot bytes per (row, local head): the bf16 payload and one 16 B LSE word.
SLOT_BYTES_PER_ROW = HEAD_DIM * 2 + 16

# Knob K31HT_DCP_COMBINE
# ("0" / unset = the served module, unchanged; "v3" = csrc/dsa/dcp_push_combine_v3.cuh, a half-warp per row, bitwise equal to
# the served kernel by construction). Read once at import, same on every rank. Fail closed: any other value, a missing v3
# source, or a world size above 16 raises. One 'K31HT_DCP_COMBINE ENGAGE' line per (process, world size) on stderr when v3
# is loaded (under CUDA graphs: at capture).
COMBINE_FORM = os.environ.get("K31HT_DCP_COMBINE", "0")
if COMBINE_FORM not in ("0", "v3"):
    raise ValueError(f"K31HT_DCP_COMBINE must be '0' or 'v3', got {COMBINE_FORM!r}")
V3_SOURCE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "jit", "csrc", "dsa", "dcp_push_combine_v3.cuh"
)
V3_SOURCE_MD5 = None
if COMBINE_FORM == "v3":
    with open(V3_SOURCE, "rb") as _f:  # missing source -> FileNotFoundError at import (fail closed)
        V3_SOURCE_MD5 = hashlib.md5(_f.read()).hexdigest()
ENGAGED: list[str] = []

# Knob SGLANG_K31_DCP_GATE_IN_COMBINE (wattn GCOMB, 11-30; "0" / unset = off = the served path unchanged; "1" / "2" = a caller may
# pass the K3 MLA output gate to dcp_push_combine, which then runs csrc/dsa/dcp_push_combine_v3g.cuh: the v3 kernel with
# out = bf16(bf16(combined) * bf16(sigmoid(gate))) in its epilogue, bitwise equal to v3 followed by the served mla_output_gate
# kernel. "1" (v1): the epilogue computes the sigmoid. "2" (v2): the kimi_k3 hook computes s = bf16(sigmoid(gate)) on the gate
# side stream right after g_proj and the epilogue only multiplies (gate_presig=True)). Read once at import, same on every rank.
# Fail closed: any other value, "1" / "2" without K31HT_DCP_COMBINE=v3, or a missing v3g source raises. One
# 'SGLANG_K31_DCP_GATE_IN_COMBINE ENGAGE' line per (process, world size, presig) on stderr when a v3g module is loaded.
_GATE_WORD = os.environ.get("SGLANG_K31_DCP_GATE_IN_COMBINE", "0")
if _GATE_WORD not in ("0", "1", "2"):
    raise ValueError(f"SGLANG_K31_DCP_GATE_IN_COMBINE must be '0', '1' or '2', got {_GATE_WORD!r}")
GATE_MODE = int(_GATE_WORD)
GATE_IN_COMBINE = GATE_MODE != 0
if GATE_IN_COMBINE and COMBINE_FORM != "v3":
    raise ValueError(f"SGLANG_K31_DCP_GATE_IN_COMBINE={_GATE_WORD} needs K31HT_DCP_COMBINE=v3 (the gate epilogue is a v3 form)")
V3G_SOURCE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "jit", "csrc", "dsa", "dcp_push_combine_v3g.cuh"
)
V3G_SOURCE_MD5 = None
if GATE_IN_COMBINE:
    with open(V3G_SOURCE, "rb") as _f:  # missing source -> FileNotFoundError at import (fail closed)
        V3G_SOURCE_MD5 = hashlib.md5(_f.read()).hexdigest()
# host-side count of gated combine launches (eager calls + graph captures), for path checks
GATE_CALLS = [0]

# Knob SGLANG_K31_DCP_ZERO_IN_COMBINE (wattn P7a, 11-30; "0" / unset = off = the served path unchanged; "1" = the DSA DCP decode
# attention skips fixup_zero_kv_rows and forward_mla passes this rank's per-row local KV counts as zero_counts, which runs the v3 /
# v3g module built with -DK31_ZCOMB=1 (see dcp_push_combine_v3.cuh): a row with count <= 0 is combined as the served fixup + W_UV
# would hand it (zero partial, -inf LSE), bitwise equal to the served chain when W_UV(0) = +0). Read once at import, same on every
# rank. Fail closed: any other value, or "1" without K31HT_DCP_COMBINE=v3, raises. One 'SGLANG_K31_DCP_ZERO_IN_COMBINE ENGAGE' line
# per (process, world size, form) on stderr when a counts module is loaded (under CUDA graphs: at capture).
_ZERO_WORD = os.environ.get("SGLANG_K31_DCP_ZERO_IN_COMBINE", "0")
if _ZERO_WORD not in ("0", "1"):
    raise ValueError(f"SGLANG_K31_DCP_ZERO_IN_COMBINE must be '0' or '1', got {_ZERO_WORD!r}")
ZERO_IN_COMBINE = _ZERO_WORD == "1"
if ZERO_IN_COMBINE and COMBINE_FORM != "v3":
    raise ValueError("SGLANG_K31_DCP_ZERO_IN_COMBINE=1 needs K31HT_DCP_COMBINE=v3 (the counts path is a v3 / v3g form)")
# host-side count of count-aware combine launches (eager calls + graph captures), for path checks
ZERO_CALLS = [0]


def _v3_module(world_size: int, zc: bool = False, zplant: int = 0) -> Module:
    """The v3 module; zc builds the count-aware form (K31_ZCOMB, SGLANG_K31_DCP_ZERO_IN_COMBINE), zplant != 0 a unit-test plant
    of it (K31_ZCOMB_PLANT), never used by the op."""
    if not 2 <= world_size <= 16:
        raise ValueError(f"K31HT_DCP_COMBINE=v3 supports world sizes 2..16, got {world_size}")
    args = make_cpp_args(world_size, is_arch_support_pdl())
    zc = zc or bool(zplant)
    flags = ["-O3"] + (["-DK31_ZCOMB=1"] if zc else []) + ([f"-DK31_ZCOMB_PLANT={int(zplant)}"] if zplant else [])
    return load_jit(
        "dcp_push_combine_v3" + ("_zc" if zc else "") + (f"_zplant{int(zplant)}" if zplant else ""),
        *args,
        cuda_files=[os.path.abspath(V3_SOURCE)],
        cuda_wrappers=[("run", f"DcpPushCombineV3Kernel<{args}>::run")],
        extra_cuda_cflags=flags,
    )


@cache_once
def _jit_module(world_size: int) -> Module:
    if COMBINE_FORM == "v3":
        mod = _v3_module(world_size)
        line = (
            f"K31HT_DCP_COMBINE ENGAGE form=v3 world={world_size} block=512 pdl={int(is_arch_support_pdl())} "
            f"src_md5={V3_SOURCE_MD5} pid={os.getpid()}"
        )
        ENGAGED.append(line)
        print(line, file=sys.stderr, flush=True)
        return mod
    args = make_cpp_args(world_size, is_arch_support_pdl())
    return load_jit(
        "dcp_push_combine",
        *args,
        cuda_files=["dsa/dcp_push_combine.cuh"],
        cuda_wrappers=[("run", f"DcpPushCombineKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def _v3g_module_build(world_size: int, presig: bool = False, plant: int = 0, zc: bool = False, zplant: int = 0) -> Module:
    """The gated v3 module; plant != 0 builds a unit-test plant (K31_GCOMB_PLANT), never used by the op; zc / zplant as in
    _v3_module (SGLANG_K31_DCP_ZERO_IN_COMBINE)."""
    if not 2 <= world_size <= 16:
        raise ValueError(f"SGLANG_K31_DCP_GATE_IN_COMBINE supports world sizes 2..16, got {world_size}")
    args = make_cpp_args(world_size, is_arch_support_pdl(), bool(presig))
    zc = zc or bool(zplant)
    flags = (
        ["-O3"]
        + ([f"-DK31_GCOMB_PLANT={int(plant)}"] if plant else [])
        + (["-DK31_ZCOMB=1"] if zc else [])
        + ([f"-DK31_ZCOMB_PLANT={int(zplant)}"] if zplant else [])
    )
    return load_jit(
        "dcp_push_combine_v3g"
        + ("_ps" if presig else "")
        + (f"_plant{int(plant)}" if plant else "")
        + ("_zc" if zc else "")
        + (f"_zplant{int(zplant)}" if zplant else ""),
        *args,
        cuda_files=[os.path.abspath(V3G_SOURCE)],
        cuda_wrappers=[("run", f"DcpPushCombineV3GKernel<{args}>::run")],
        extra_cuda_cflags=flags,
    )


@cache_once
def _jit_gate_module(world_size: int, presig: bool) -> Module:
    if not GATE_IN_COMBINE:
        raise RuntimeError("a gate was passed to dcp_push_combine but SGLANG_K31_DCP_GATE_IN_COMBINE is off")
    mod = _v3g_module_build(world_size, presig)
    line = (
        f"SGLANG_K31_DCP_GATE_IN_COMBINE ENGAGE form=v3g presig={int(bool(presig))} word={GATE_MODE} world={world_size} block=512 pdl={int(is_arch_support_pdl())} "
        f"src_md5={V3G_SOURCE_MD5} pid={os.getpid()}"
    )
    ENGAGED.append(line)
    print(line, file=sys.stderr, flush=True)
    return mod


@cache_once
def _jit_zc_module(world_size: int) -> Module:
    if not ZERO_IN_COMBINE:
        raise RuntimeError("zero_counts were passed to dcp_push_combine but SGLANG_K31_DCP_ZERO_IN_COMBINE is off")
    mod = _v3_module(world_size, zc=True)
    line = (
        f"SGLANG_K31_DCP_ZERO_IN_COMBINE ENGAGE form=v3zc world={world_size} block=512 pdl={int(is_arch_support_pdl())} "
        f"src_md5={V3_SOURCE_MD5} pid={os.getpid()}"
    )
    ENGAGED.append(line)
    print(line, file=sys.stderr, flush=True)
    return mod


@cache_once
def _jit_gate_zc_module(world_size: int, presig: bool) -> Module:
    if not (GATE_IN_COMBINE and ZERO_IN_COMBINE):
        raise RuntimeError("a gate and zero_counts were passed to dcp_push_combine but a word is off")
    mod = _v3g_module_build(world_size, presig, zc=True)
    line = (
        f"SGLANG_K31_DCP_ZERO_IN_COMBINE ENGAGE form=v3gzc presig={int(bool(presig))} world={world_size} block=512 "
        f"pdl={int(is_arch_support_pdl())} src_md5={V3G_SOURCE_MD5} pid={os.getpid()}"
    )
    ENGAGED.append(line)
    print(line, file=sys.stderr, flush=True)
    return mod


_COMM_MAP: dict[int, Communicator] = {}


def register_comm(comm: Communicator) -> None:
    """Register the communicator whose push plane carries the exchange (one per
    world size: the op keys on it)."""
    prev = _COMM_MAP.get(comm.world_size)
    assert prev is None or prev is comm, (
        f"a different communicator is already registered for world_size="
        f"{comm.world_size}"
    )
    _COMM_MAP[comm.world_size] = comm


def is_registered(world_size: int) -> bool:
    return world_size in _COMM_MAP


@register_custom_op(mutates_args=["out"])
def _push_combine_op(
    world_size: int,
    v: torch.Tensor,
    lse: torch.Tensor,
    out: torch.Tensor,
    lse_base_e: bool,
) -> None:
    _jit_module(world_size).run(_COMM_MAP[world_size], v, lse, out, lse_base_e)


@register_custom_op(mutates_args=["out"])
def _push_combine_gate_op(
    world_size: int,
    v: torch.Tensor,
    lse: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    lse_base_e: bool,
    presig: bool,
) -> None:
    _jit_gate_module(world_size, presig).run(_COMM_MAP[world_size], v, lse, gate, out, lse_base_e)


@register_custom_op(mutates_args=["out"])
def _push_combine_zc_op(
    world_size: int,
    v: torch.Tensor,
    lse: torch.Tensor,
    counts: torch.Tensor,
    out: torch.Tensor,
    lse_base_e: bool,
) -> None:
    _jit_zc_module(world_size).run(_COMM_MAP[world_size], v, lse, counts, out, lse_base_e)


@register_custom_op(mutates_args=["out"])
def _push_combine_gate_zc_op(
    world_size: int,
    v: torch.Tensor,
    lse: torch.Tensor,
    counts: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    lse_base_e: bool,
    presig: bool,
) -> None:
    _jit_gate_zc_module(world_size, presig).run(_COMM_MAP[world_size], v, lse, counts, gate, out, lse_base_e)


def dcp_push_combine(
    world_size: int,
    v: torch.Tensor,
    lse: torch.Tensor,
    *,
    is_lse_base_on_e: bool = True,
    gate: torch.Tensor | None = None,
    gate_presig: bool = False,
    zero_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combine DCP partials ``v`` [B, H, 128] bf16 with LSE ``lse`` [B, H] fp32
    across the ``world_size`` ranks of the registered communicator; returns this
    rank's heads as [B, H / world_size * 128] bf16. With ``gate`` (bf16, the shape
    of the result, contiguous; SGLANG_K31_DCP_GATE_IN_COMBINE=1 / 2 only) the result is
    bf16(result * bf16(sigmoid(gate))), bitwise the served mla_output_gate pair; with
    gate_presig the gate already holds bf16(sigmoid(.)) and is only multiplied. With ``zero_counts`` (int32 [<= B], this rank's
    local KV count of each attention row; SGLANG_K31_DCP_ZERO_IN_COMBINE=1 only) a row with count <= 0 is combined as a zero
    partial with a -inf LSE (the served fixup_zero_kv_rows rule), whatever v and lse hold there."""
    batch, num_heads, head_dim = v.shape
    assert head_dim == HEAD_DIM and num_heads % world_size == 0
    out = v.new_empty((batch, num_heads // world_size * HEAD_DIM))
    if zero_counts is not None:
        assert zero_counts.dtype == torch.int32 and zero_counts.dim() == 1 and zero_counts.shape[0] <= batch
        ZERO_CALLS[0] += 1
        if gate is None:
            _push_combine_zc_op(world_size, v, lse, zero_counts.contiguous(), out, is_lse_base_on_e)
        else:
            GATE_CALLS[0] += 1
            _push_combine_gate_zc_op(
                world_size, v, lse, zero_counts.contiguous(), gate, out, is_lse_base_on_e, bool(gate_presig)
            )
        return out
    if gate is None:
        _push_combine_op(world_size, v, lse, out, is_lse_base_on_e)
    else:
        GATE_CALLS[0] += 1
        _push_combine_gate_op(world_size, v, lse, gate, out, is_lse_base_on_e, bool(gate_presig))
    return out
