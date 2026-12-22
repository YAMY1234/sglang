"""Ergo's sequence-parallel extend collectives as NVLS multimem kernels
(``SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM``).

Two persistent symmetric buffers on the attention TP group, each
``[rows, hidden]`` BF16 with ``rows`` the largest extend pass. A row-parallel
projection writes its TP-partial output straight into ``partial`` and the
reduce-scatter reduces this rank's rows from the multicast alias
(``multimem.ld_reduce``); the all-gather multicast-stores this rank's rows into
every rank's ``gathered``. Neither stages a copy. Both kernels barrier on the
group workspace's pull semaphores at entry and exit and run on the compute
stream, as the custom all-reduce does, so a buffer is rewritten only after every
rank is done reading it.

``SGLANG_ERGO_SP_EXACT_PULL_RS`` (with the knob above): the reduce-scatter reads every
rank's ``partial`` rows with plain loads and sums them in NCCL's ring order, owner
last, rounding to BF16 after every hop: bit-identical to the BF16 NCCL ring
reduce-scatter of the NCCL path (``multimem.ld_reduce`` accumulates in FP32 and is
1-2 BF16 ulps off on ~40 % of the outputs). Checked against the group's NCCL
reduce-scatter when the plane is made.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel, get_schedule

logger = logging.getLogger(__name__)

# Launch widths of sp_collective's pull reduce-scatter and direct all-gather.
# Measured on VR200 TP8 (2 x 4, one NVLink domain) at H 8192 and 1.5K-16K rows:
# both are link-bound from 32 blocks up, the reduce-scatter 1-3 % faster at 192.
# The kernels clamp a width to the communicator's pull width (one block per SM:
# 152 on GB300, where 192 launches as 152).
_RS_BLOCKS = 192
_AG_BLOCKS = 32
_BLOCK_SIZE = 1024


class MultimemPlane:
    """The two buffers of one attention TP group and their multicast addresses."""

    def __init__(
        self,
        *,
        world_size: int,
        partial: torch.Tensor,
        partial_mc: int,
        gathered: torch.Tensor,
        gathered_mc: int,
        owner: object,
        partial_peers: Optional[list[int]] = None,
    ) -> None:
        self.world_size = world_size
        self.partial = partial
        self.partial_mc = partial_mc
        self.gathered = gathered
        self.gathered_mc = gathered_mc
        # Keeps the symmetric allocation alive.
        self._owner = owner
        # Every rank's `partial` mapped here, in rank order: the exact pull
        # reduce-scatter (SGLANG_ERGO_SP_EXACT_PULL_RS); None runs multimem.ld_reduce.
        self.partial_peers = partial_peers

    @property
    def max_rows(self) -> int:
        return self.partial.shape[0]

    def fits(self, padded_rows: int, width: int) -> bool:
        return padded_rows <= self.max_rows and width == self.partial.shape[1]

    def partial_rows(self, padded_rows: int) -> torch.Tensor:
        """``[padded_rows, hidden]`` storage for a TP-partial projection output
        that :meth:`reduce_scatter` reads in place."""
        return self.partial[:padded_rows]

    def reduce_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the sum over ranks of ``partial``, a leading
        :meth:`partial_rows` slice whose rows split evenly over the ranks."""
        from sglang.kernels.ops.communication import sp_collective

        padded_rows = partial.shape[0]
        assert partial.data_ptr() == self.partial.data_ptr()
        if self.partial_peers is not None:
            return self.reduce_scatter_exact(
                partial,
                partial.new_empty((padded_rows // self.world_size, partial.shape[1])),
            )
        return sp_collective.reduce_scatter_pull(
            self.world_size,
            partial,
            partial.new_empty((padded_rows // self.world_size, partial.shape[1])),
            None,
            input_mc_ptr=self.partial_mc,
            tuning=sp_collective.Tuning(_RS_BLOCKS, _BLOCK_SIZE),
        )

    def reduce_scatter_exact(
        self, partial: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        """`reduce_scatter` on the exact pull kernel, BF16 after every hop as the
        group's BF16 NCCL ring rounds, into `output`."""
        from sglang.kernels.ops.communication import sp_collective

        return sp_collective.reduce_scatter_pull_exact(
            self.world_size,
            partial,
            output,
            input_peers=self.partial_peers,
            bf16_hops=True,
            tuning=sp_collective.Tuning(_RS_BLOCKS, _BLOCK_SIZE),
        )

    def all_gather(self, local_rows: torch.Tensor) -> torch.Tensor:
        """Every rank's rows in rank order, ``[world_size * rows, hidden]``; a view
        of ``gathered`` that the next all-gather overwrites."""
        from sglang.kernels.ops.communication import sp_collective

        output = self.gathered[: local_rows.shape[0] * self.world_size]
        sp_collective.all_gather_direct(
            self.world_size,
            local_rows.contiguous(),
            output,
            output_mc_ptr=self.gathered_mc,
            tuning=sp_collective.Tuning(_AG_BLOCKS, _BLOCK_SIZE),
        )
        return output


def _max_pass_rows(world_size: int) -> int:
    schedule = get_schedule()
    chunked = schedule.chunked_prefill_size or 0
    rows = max(chunked, schedule.max_prefill_tokens or 0)
    return -(-rows // world_size) * world_size


@cache_once
def get_multimem_plane(hidden_size: int) -> Optional[MultimemPlane]:
    """The attention TP group's plane, created on the first call (a collective:
    every rank of the group makes it at the same point, before CUDA graph
    capture); None when the knob is off or the group cannot multicast."""
    if not envs.SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM.get():
        return None
    from sglang.kernels.ops.communication import sp_collective
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        SymmetricBuffer,
        WorkspaceRequest,
        request_group_workspace,
    )

    coordinator = get_parallel().attn_tp_group
    world_size = coordinator.world_size
    rows = _max_pass_rows(world_size)
    if world_size == 1 or rows == 0:
        return None
    # Pull semaphores only: the pull width is one block per SM (152 on GB300);
    # sp_collective clamps the launch widths above to it.
    lease = request_group_workspace(
        coordinator, WorkspaceRequest(owner="ergo_seq_parallel", semaphores=1)
    )
    if lease is None or not lease.has_multicast:
        logger.warning(
            "SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM: the attention TP group has no "
            "multicast symmetric workspace; the sequence-parallel extend keeps NCCL."
        )
        return None
    try:
        sp_collective.register_comm(lease.get_communicator, world_size=world_size)
    except AssertionError:
        logger.warning(
            "SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM: another TP%d communicator owns the "
            "sp_collective kernels; the sequence-parallel extend keeps NCCL.",
            world_size,
        )
        return None
    buffer_bytes = rows * hidden_size * torch.bfloat16.itemsize
    symmetric = SymmetricBuffer(
        coordinator.cpu_group, coordinator.device, 2 * buffer_bytes
    )
    if symmetric.multicast_ptr == 0:
        # The workspace's multicast probe passed on every rank, so this does not
        # split the ranks.
        raise RuntimeError("Ergo multimem buffers got no multicast mapping")
    local = symmetric.slabs[coordinator.rank_in_group]
    exact = envs.SGLANG_ERGO_SP_EXACT_PULL_RS.get()
    plane = MultimemPlane(
        world_size=world_size,
        partial=local[:buffer_bytes].view(torch.bfloat16).view(rows, hidden_size),
        partial_mc=symmetric.multicast_ptr,
        gathered=local[buffer_bytes:].view(torch.bfloat16).view(rows, hidden_size),
        gathered_mc=symmetric.multicast_ptr + buffer_bytes,
        owner=symmetric,
        partial_peers=(
            [slab.data_ptr() for slab in symmetric.slabs] if exact else None
        ),
    )
    if exact:
        check_exact_reduce_scatter(plane, coordinator)
    if coordinator.rank_in_group == 0:
        logger.info(
            "Ergo sequence-parallel multimem collectives: TP%d, 2 x %d rows x %d, "
            "%.0f MB symmetric",
            world_size,
            rows,
            hidden_size,
            2 * buffer_bytes / (1 << 20),
        )
        if exact:
            logger.info(
                "SGLANG_ERGO_SP_EXACT_PULL_RS: exact pull reduce-scatter (BF16 ring "
                "hops) equals the group's NCCL reduce-scatter"
            )
    return plane


def check_exact_reduce_scatter(plane: MultimemPlane, group) -> None:
    """Raise unless the exact pull reduce-scatter equals `group`'s NCCL one at the
    smallest and the largest sequence-parallel pass: NCCL's ring must follow rank
    order and round to BF16 per hop. Random per-rank partials make a BF16 ring sum
    order-dependent on ~40 % of the outputs. Uses the plane's own buffers only."""
    world_size, rank = plane.world_size, group.rank_in_group
    min_tokens = envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS.get()
    smallest = min(plane.max_rows, -(-min_tokens // world_size) * world_size)
    own = torch.Generator(device=plane.partial.device).manual_seed(1 + rank)
    for rows in sorted({smallest, plane.max_rows}):
        partial = plane.partial_rows(rows)
        partial.normal_(generator=own)
        local = rows // world_size
        expected = plane.gathered[:local]
        group.reduce_scatter_tensor(expected, partial)
        actual = plane.reduce_scatter_exact(partial, plane.gathered[local : 2 * local])
        if not torch.equal(actual, expected):
            raise RuntimeError(
                "SGLANG_ERGO_SP_EXACT_PULL_RS: the exact pull reduce-scatter differs "
                f"from the group's NCCL reduce-scatter at {rows} rows; it needs a BF16 "
                "NCCL ring in rank order"
            )
