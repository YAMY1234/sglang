"""Decode block top-k through the cluster top-k kernel (`qsa_topk_cluster`), for
SGLANG_QSA_TOPK_CLUSTER=1. Returns None outside the kernel's range so the caller keeps fast_topk.

Rows of at most SPLIT blocks run on a build compiled for a SPLIT-wide view (fewer register slots
a thread), longer rows on the full-width build; each launch skips the other class from the row
ends on the device, so there is no host sync and both launches are graph-safe."""

import logging
import os

import torch

from sglang.kernels.ops.attention.qsa_topk_cluster import kernel as _k

logger = logging.getLogger(__name__)
SPLIT = int(os.environ.get("SGLANG_QSA_TOPK_CLUSTER_SPLIT", "32768"))
_logged = set()


def topk(logits: torch.Tensor, lengths: torch.Tensor, k: int, ratio: int = 4):
    if (
        logits.dtype != torch.float32
        or logits.stride(1) != 1
        or not _k.supports(logits, _k.PAIR_MAX_ROWS)
    ):
        if ("skip", logits.shape[1]) not in _logged:
            _logged.add(("skip", logits.shape[1]))
            logger.info("QSA cluster top-k skipped shape=%s", tuple(logits.shape))
        return None
    n = lengths if lengths.dtype == torch.int32 else lengths.to(torch.int32)
    rows = logits.shape[0]
    out = torch.empty(rows, k, dtype=torch.int32, device=logits.device)
    # The kernel's token selection is not used here; positions and lengths only feed it.
    sel = torch.empty(rows, k * ratio + ratio - 1, dtype=torch.int32, device=logits.device)
    if SPLIT and logits.shape[1] > SPLIT:
        _k.launch(logits[:, :SPLIT], n, n, n, out, ratio, k * ratio, out=sel, cls=1, lim=SPLIT)
        _k.launch(logits, n, n, n, out, ratio, k * ratio, out=sel, cls=2, lim=SPLIT)
    else:
        _k.launch(logits, n, n, n, out, ratio, k * ratio, out=sel)
    if logits.shape[1] not in _logged:
        _logged.add(logits.shape[1])
        logger.info("QSA cluster top-k engaged rows=%d width=%d", rows, logits.shape[1])
    return out
