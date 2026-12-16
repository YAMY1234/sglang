"""Row-wise top-k of a score matrix, resolved once per platform."""

from __future__ import annotations

import torch

from sglang._lazy_import import LazyImport
from sglang.srt.utils import is_flashinfer_available

if is_flashinfer_available():
    # Resolved on first call, like the renorm kernels.
    _flashinfer_top_k = LazyImport("flashinfer", "top_k")
else:
    _flashinfer_top_k = None


# FlashInfer's tie-break modes run on its filtered top-k, which takes k <= 2048.
_TIE_BREAK_MAX_K = 2048


def radix_topk(
    scores: torch.Tensor, k: int, sorted: bool = True, lowest_id_ties: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``k`` largest values of each row of ``scores`` and their int64 ids,
    sorted descending unless ``sorted`` is False.

    FlashInfer's radix select reads each row once and is several times faster
    than ``torch.topk`` on a large vocabulary. It runs in deterministic mode:
    when values tie at the k-th place, which of the tied ids are returned is
    fixed for a given input, but it may differ from ``torch.topk``'s choice.
    With ``lowest_id_ties`` and ``k <= 2048`` the lowest tied ids are returned
    and a sorted result orders ties by id, so the selection does not depend on
    the row's width or on how it is split across vocab shards.
    Without FlashInfer, or for a tensor that is not on the GPU, this is
    ``torch.topk``.
    """
    if _flashinfer_top_k is not None and scores.is_cuda:
        # FlashInfer only reads dense rows.
        return _flashinfer_top_k(
            scores.contiguous(),
            k,
            sorted=sorted,
            deterministic=True,
            # TopKTieBreak.SMALL
            tie_break=1 if lowest_id_ties and k <= _TIE_BREAK_MAX_K else 0,
        )
    return torch.topk(scores, k, dim=-1, sorted=sorted)


__all__ = ["radix_topk"]
