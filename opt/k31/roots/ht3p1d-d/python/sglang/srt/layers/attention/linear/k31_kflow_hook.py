# c1lat KFP3 v0.1 (11-30 PST, Claude Code; K3.1 campaign, RIG ONLY): the deferred-mode operands of vLLM's SpKdaCore (KdaFlow), from
# wzhao18/vllm eafa84b50 specialized_decode/cutedsl/kda (sp.py run l.464-506, flow.py item_info l.543-562); Modified by NVIDIA.
"""KflowDeferredOperands: graph-static accepted / record_rows / pending for the KdaFlow verify under SGLANG_K31_KDA_CONV_DS_WINDOW.

vLLM's deferred contract (flow.py item_info): per request, offset = accepted - 1, state slot = slots[request, offset], rec =
record_rows[request], pending = pending[rec] clamped to [0, q] when rec >= 0 (else 0), conv window offset = offset + pending - 1 when
pending > 0. With records the slot table is [n, 1] (sp.py run docstring), so accepted is 1 for every request and the window roll comes
from pending alone. Ours: record slot = mamba slot (record_rows = the batch's mamba cache indices; a padded row keeps -1, so pending 0
and no fold); pending = MambaPool.kda_fold_pending ([slots + 1] int32, written by the commit after sampling = accept_lens, zeroed on
admission and slot reuse; the last entry is the null rows' scratch, which no verify reads)."""
import torch


class KflowDeferredOperands:
    def __init__(self, max_bs: int, device, pending: torch.Tensor):
        if pending is None or pending.dtype != torch.int32 or pending.dim() != 1:
            raise RuntimeError("KdaFlow deferred operands need SGLANG_OPT_KDA_PENDING_FOLD's int32 kda_fold_pending")
        self.accepted = torch.ones(max_bs, dtype=torch.int32, device=device)
        self.record_rows = torch.full((max_bs,), -1, dtype=torch.int32, device=device)
        self.pending = pending

    def operands(self, cache_indices: torch.Tensor, n: int):
        """(accepted [n], record_rows [n], pending) for the batch's first n requests; one stream-ordered copy (graph-capturable)."""
        if n > self.accepted.numel():
            raise RuntimeError(f"KdaFlow deferred operands: {n} requests > max_bs {self.accepted.numel()}")
        rows = self.record_rows[:n]
        rows.copy_(cache_indices[:n])
        return self.accepted[:n], rows, self.pending
