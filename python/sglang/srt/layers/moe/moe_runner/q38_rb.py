"""MOEB1 rank-balanced MoE (SGLANG_Q38_MOE_RB=1 at boot; q38_ab key; default off).

At load, every NVFP4 512-expert EP4 layer gathers the other ranks' processed experts (FC1 / FC2 weights and block
scales; FC1 / FC2 alphas), so every rank holds all 512. The layer's own parameters become views of this rank's slice of
the gathered buffers (the served EP path reads the same bytes). With the gate on, the decode front splits each
step's routed union into 4 contiguous chunks by expert id and the FC engine runs this rank's chunk on the 512-expert
tensors (q38_fce / decode_front). Input scales are global maxima (flashinfer_trtllm), so an expert's FC2 row is the
same on every rank."""
from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

_BOOT = os.environ.get("SGLANG_Q38_MOE_RB", "0") == "1"
E, NLOC = 512, 128
BIG = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")  # rebound to slice views
SMALL = ("g1_alphas", "g2_alphas")  # gathered copies only
_REP: dict = {}  # this rank's w13 slice data_ptr -> (w13, s13, w2, s2, a1, a2) over all 512 experts


def _eligible(m) -> bool:
    w = getattr(m, "w13_weight", None)
    return (w is not None and isinstance(w, torch.Tensor) and w.dtype == torch.uint8
            and getattr(m, "num_experts", None) == E and getattr(m, "num_local_experts", None) == NLOC
            and all(isinstance(getattr(m, n, None), torch.Tensor) for n in BIG + SMALL))


def _gather(t: torch.Tensor, n: int, group) -> torch.Tensor:
    assert t.is_contiguous() and t.shape[0] == NLOC, (tuple(t.shape), t.stride())
    src = t.view(-1).view(torch.uint8)  # bytes: fp8 / fp32 / uint8 alike
    buf = torch.empty(n * src.numel(), dtype=torch.uint8, device=t.device)
    torch.distributed.all_gather_into_tensor(buf, src, group=group)
    return buf.view(t.dtype).view((n * NLOC,) + tuple(t.shape[1:]))


def replicate(model) -> int:
    """Gather all experts onto every rank (boot, before memory profiling and capture). Returns the layer count."""
    if not _BOOT:
        return 0
    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    g = get_moe_ep_group()
    n, r = g.world_size, g.rank_in_group
    mods = [m for m in model.modules() if _eligible(m)]
    if n * NLOC != E or not mods:
        logger.warning("Q38_MOE_RB off: ep world %d, %d eligible layers", n, len(mods))
        return 0
    torch.cuda.synchronize()
    free0 = torch.cuda.mem_get_info()[0]
    for m in mods:
        assert m.moe_ep_rank == r, (m.moe_ep_rank, r)
        full = {}
        for name in BIG + SMALL:
            p = getattr(m, name)
            full[name] = _gather(p.data, n, g.device_group)
        for name in BIG:
            getattr(m, name).data = full[name][r * NLOC:(r + 1) * NLOC]
        _REP[m.w13_weight.data.data_ptr()] = tuple(full[k] for k in BIG + SMALL)
    torch.cuda.synchronize()
    logger.info("Q38_MOE_RB replicated %d layers: %.2f GiB more per GPU", len(mods),
                (free0 - torch.cuda.mem_get_info()[0]) / 2**30)
    return len(mods)


def get(w13: torch.Tensor):
    """(w13, s13, w2, s2, a1, a2) over all 512 experts for the layer whose local w13 is ``w13``, or None."""
    return _REP.get(w13.data_ptr())
