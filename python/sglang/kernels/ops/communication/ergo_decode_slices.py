"""Ergo decode with the residual stream sliced over the attention TP group
(``SGLANG_ERGO_DECODE_SLICES``).

Each rank of a TP group keeps the residual rows of its own token slice. A
row-parallel projection (``wo``, the shared expert's or the dense FFN's down
projection) writes its TP-partial output into ``partial``, a symmetric buffer;
one kernel (``ergo_decode_slices.cuh``) then sums this rank's rows over the
ranks, runs the norm / blend / next-norm epilogue on them and multicast-stores
the next sublayer's BF16 input into every rank's ``gathered``. That replaces an
all-reduce of every row plus the norm kernel over every row.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

_CUH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "ergo_decode_slices.cuh"
)


# Threads per row's block: per layer at 704 rows, 256: 81.5 us, 512: 82.9, 1024: 87.9.
_THREADS = 256
# The side-stream reduce-scatter: 2 blocks of 704 rows took 117 us, MegaMoE 268 us.
_SIDE_BLOCKS, _SIDE_THREADS = 2, 1024


@cache_once
def _module(world_size: int, hidden_size: int, threads: int):
    args = make_cpp_args(world_size, hidden_size, threads, is_arch_support_pdl())
    return load_jit(
        "ergo_decode_slices",
        *args,
        cuda_files=[_CUH],
        cuda_wrappers=[
            (
                "reduce_norm_gather",
                f"ErgoDecodeSlicesKernel<{args}>::reduce_norm_gather",
            )
        ],
        extra_cuda_cflags=["-O3"],
    )


class DecodeSlices:
    """The symmetric buffers of one attention TP group: ``partial`` and
    ``gathered``, each [max_rows, hidden] BF16. Created before CUDA graph capture
    (a collective on the group)."""

    def __init__(self, coordinator, hidden_size: int, max_rows: int) -> None:
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            SymmetricBuffer,
            WorkspaceRequest,
            request_group_workspace,
        )

        self.world_size = coordinator.world_size
        self.rank = coordinator.rank_in_group
        self.hidden_size = hidden_size
        self.max_rows = -(-max_rows // self.world_size) * self.world_size
        slice_rows = self.max_rows // self.world_size
        self.lease = request_group_workspace(
            coordinator,
            WorkspaceRequest(owner="ergo_decode_slices", semaphores=slice_rows),
        )
        if self.lease is None or not self.lease.has_multicast:
            raise RuntimeError(
                "SGLANG_ERGO_DECODE_SLICES: the attention TP group has no multicast "
                "symmetric workspace"
            )
        nbytes = self.max_rows * hidden_size * torch.bfloat16.itemsize
        self._partial = SymmetricBuffer(
            coordinator.cpu_group, coordinator.device, nbytes
        )
        self._gathered = SymmetricBuffer(
            coordinator.cpu_group, coordinator.device, nbytes
        )
        if self._gathered.multicast_ptr == 0:
            raise RuntimeError("SGLANG_ERGO_DECODE_SLICES: no multicast mapping")
        view = lambda buf: (
            buf.slabs[self.rank].view(torch.bfloat16).view(self.max_rows, hidden_size)
        )
        self.partial = view(self._partial)
        self.gathered = view(self._gathered)
        self.partial_peers = [slab.data_ptr() for slab in self._partial.slabs]
        self._slice_rows = slice_rows
        self._comm = None
        self.float_weights: dict = {}
        self.side_stream: Optional[torch.cuda.Stream] = None
        self.threads = _THREADS

    def fits(self, num_rows: int) -> bool:
        return 0 < num_rows <= self.max_rows and num_rows % self.world_size == 0

    def own_rows(self, num_rows: int) -> slice:
        rows = num_rows // self.world_size
        return slice(self.rank * rows, (self.rank + 1) * rows)

    def comm(self):
        if self._comm is None:
            self._comm = self.lease.get_communicator(pull_blocks=self._slice_rows)
        return self._comm

    def reduce_aside(self, num_rows: int) -> torch.Tensor:
        """Start this rank's rows of ``partial[:num_rows]`` summed over the ranks
        (FP32, rounded to BF16 once) on a side stream; ``join`` before reading
        them. Two blocks: the SMs that MegaMoE's whole-grid launch leaves free
        (SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS)."""
        from sglang.kernels.ops.communication import sp_collective

        if self.side_stream is None:
            self.side_stream = torch.cuda.Stream()
            sp_collective.register_comm(self.comm, world_size=self.world_size)
        rows = torch.empty(
            (num_rows // self.world_size, self.hidden_size),
            dtype=torch.bfloat16,
            device=self.partial.device,
        )
        self.side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.side_stream):
            sp_collective.reduce_scatter_pull_exact(
                self.world_size,
                self.partial[:num_rows],
                rows,
                input_peers=self.partial_peers,
                tuning=sp_collective.Tuning(_SIDE_BLOCKS, _SIDE_THREADS),
            )
        return rows

    def join(self) -> None:
        torch.cuda.current_stream().wait_stream(self.side_stream)

    def as_float(self, weight: torch.Tensor) -> torch.Tensor:
        """An FP32 copy of a norm weight, made once (in warmup, before capture)."""
        if weight.dtype == torch.float32:
            return weight
        key = weight.data_ptr()
        if key not in self.float_weights:
            self.float_weights[key] = weight.float()
        return self.float_weights[key]

    def reduce_norm_gather(
        self,
        num_rows: int,
        residual: torch.Tensor,
        *,
        branch_norm_weight: torch.Tensor,
        branch_coefficient: torch.Tensor,
        residual_coefficient: torch.Tensor,
        next_norm_weight: torch.Tensor,
        eps: float,
        routed: Optional[torch.Tensor] = None,
        shared_norm_weight: Optional[torch.Tensor] = None,
        shared_rows: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``partial[:num_rows]`` summed over the ranks on this rank's rows,
        normed and blended into ``residual`` (this rank's FP32 rows); with
        ``routed`` (this rank's routed rows), the MoE output's shared-expert norm
        first; with ``shared_rows`` (``reduce_aside``'s), that sum is not taken
        again. Returns this rank's new residual rows and the next sublayer's
        input, every row: a view of ``gathered`` that the next call overwrites."""
        residual_out = torch.empty_like(residual)
        _module(self.world_size, self.hidden_size, self.threads).reduce_norm_gather(
            self.comm(),
            self.partial_peers,
            self._gathered.multicast_ptr,
            routed,
            shared_rows,
            residual,
            residual_out,
            None if shared_norm_weight is None else self.as_float(shared_norm_weight),
            self.as_float(branch_norm_weight),
            self.as_float(branch_coefficient),
            self.as_float(residual_coefficient),
            self.as_float(next_norm_weight),
            eps,
        )
        return residual_out, self.gathered[:num_rows]
