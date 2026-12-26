"""Length-sorted request groups for TRT-LLM decode attention, built once per forward.

A full-attention decode call that splits its requests into length groups, or reorders
them longest first, sorts the requests by KV length and gathers the query, block table
and seq lens before its FMHA launches. Only the query depends on the layer: the order and the
gathered block tables and seq lens are the same for every call of a forward.
``DecodeGroupPlans`` builds them at the first call and later calls reuse them, so a call
keeps one query gather, the FMHA launches on contiguous slices, and one output scatter.
The groups and their order are the stock ones, so the output is bitwise unchanged.
"""

from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import torch


class DecodeGroupPlan(NamedTuple):
    # [bs] request indices sorted by KV length, ascending unless built `descending`.
    order: torch.Tensor
    # [bs] position of each request in `order`; a gather by it restores the output,
    # which is faster than an index_copy_ scatter by `order`.
    inverse: torch.Tensor
    # [bs, max_pages] and [bs]: the block tables and seq lens in `order`.
    block_tables: torch.Tensor
    seq_lens: torch.Tensor


class DecodeGroupPlans:
    """Plans of the current forward, keyed by the metadata tensors a call passes in."""

    def __init__(self):
        self._plans: dict[tuple, DecodeGroupPlan] = {}

    def reset(self) -> None:
        # Call at every forward-metadata init: a plan is only valid within one forward,
        # and buffers of the next forward may reuse the same addresses.
        self._plans = {}

    def get(
        self,
        *,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        descending: bool = False,
    ) -> DecodeGroupPlan:
        key = (
            block_tables.data_ptr(),
            tuple(block_tables.shape),
            seq_lens.data_ptr(),
            seq_lens.shape[0],
            descending,
        )
        plan = self._plans.get(key)
        if plan is None:
            order = torch.argsort(seq_lens, descending=descending)
            inverse = torch.empty_like(order)
            inverse[order] = torch.arange(order.shape[0], device=order.device)
            plan = DecodeGroupPlan(
                order=order,
                inverse=inverse,
                block_tables=block_tables.index_select(0, order),
                seq_lens=seq_lens.index_select(0, order),
            )
            self._plans[key] = plan
        return plan


def group_sizes(num_requests: int, num_splits: int) -> list[int]:
    """Section sizes of torch.tensor_split(x, num_splits) for len(x) == num_requests."""
    base, extra = divmod(num_requests, num_splits)
    return [base + 1 if i < extra else base for i in range(num_splits)]


def run_planned_groups(
    *,
    query: torch.Tensor,
    plan: DecodeGroupPlan,
    num_splits: int,
    q_len_per_req: int,
    out: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    run_group: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """Run the length groups of `plan`; same groups and order as the per-call stock path.

    ``run_group(query, block_tables, seq_lens, out)`` launches one FMHA and writes into
    ``out``. Returns [num_tokens, num_heads, head_dim].
    """
    num_requests = plan.order.shape[0]
    num_heads, head_dim = query.shape[-2], query.shape[-1]
    query_by_request = query.view(num_requests, q_len_per_req, num_heads, head_dim)
    sorted_query = query_by_request.index_select(0, plan.order)
    sorted_output = torch.empty(
        query_by_request.shape, dtype=out_dtype, device=query.device
    )
    start = 0
    for size in group_sizes(num_requests, num_splits):
        end = start + size
        run_group(
            sorted_query[start:end].reshape(-1, num_heads, head_dim),
            plan.block_tables[start:end],
            plan.seq_lens[start:end],
            sorted_output[start:end].view(-1, num_heads, head_dim),
        )
        start = end
    output_by_request = (
        out.view_as(query_by_request)
        if out is not None
        else torch.empty_like(sorted_output)
    )
    torch.index_select(sorted_output, 0, plan.inverse, out=output_by_request)
    return output_by_request.view(-1, num_heads, head_dim)
