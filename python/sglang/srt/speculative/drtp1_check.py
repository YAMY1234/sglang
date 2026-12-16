"""DRTP1 rank-agreement check (SGLANG_DRTP1_TOKCHECK=1, check runs only: eager collectives every round).
Per decode round, compares across the target TP group: the draft tokens and draft probabilities the verify reads
(must be equal), the committed tokens, and the next round's draft hidden state (bitwise equality = deterministic
replicated draft). Counters are logged every SGLANG_DRTP1_TOKCHECK_EVERY rounds (default 100)."""

import logging
import os

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_DRTP1_TOKCHECK", "0") == "1"
_EVERY = int(os.environ.get("SGLANG_DRTP1_TOKCHECK_EVERY", "100"))
_STATS = {"rounds": 0, "tok": 0, "probs": 0, "out": 0, "hid": 0, "hid_n": 0, "hid_maxabs": 0.0}


def _sig(t: torch.Tensor) -> torch.Tensor:
    """[3] int64 signature of the raw bytes: count, sum, position-weighted sum (int32 words)."""
    t = t.detach().contiguous()
    b = t.view(-1).view(torch.uint8)
    pad = (-b.numel()) % 4
    if pad:
        b = torch.cat([b, b.new_zeros(pad)])
    w = b.view(torch.int32).to(torch.int64)
    idx = torch.arange(1, w.numel() + 1, device=w.device, dtype=torch.int64)
    return torch.stack([w.new_tensor(w.numel()), w.sum(), (w * idx).sum()])


def _differs(sig: torch.Tensor, group) -> bool:
    world = group.world_size
    out = torch.empty((world, sig.numel()), dtype=sig.dtype, device=sig.device)
    torch.distributed.all_gather_into_tensor(out, sig, group=group.device_group)
    return bool((out != out[0:1]).any().item())


def after_round(verify_input, batch_output) -> None:
    from sglang.srt.distributed.parallel_state import get_tp_group

    group = get_tp_group()
    if group.world_size <= 1:
        return
    s = _STATS
    s["rounds"] += 1
    if verify_input is not None and getattr(verify_input, "draft_token", None) is not None:
        s["tok"] += _differs(_sig(verify_input.draft_token), group)
        if getattr(verify_input, "draft_probs", None) is not None:
            s["probs"] += _differs(_sig(verify_input.draft_probs), group)
    nti = getattr(batch_output, "next_token_ids", None)
    if nti is not None:
        s["out"] += _differs(_sig(nti), group)
    nd = getattr(batch_output, "next_draft_input", None)
    hid = getattr(nd, "hidden_states", None) if nd is not None else None
    if hid is not None and hid.numel():
        s["hid_n"] += 1
        if _differs(_sig(hid), group):
            s["hid"] += 1
            h = hid.detach().float().contiguous()
            g = torch.empty((group.world_size,) + tuple(h.shape), dtype=h.dtype, device=h.device)
            torch.distributed.all_gather_into_tensor(g, h, group=group.device_group)
            s["hid_maxabs"] = max(s["hid_maxabs"], float((g - g[0:1]).abs().max().item()))
    if s["rounds"] % _EVERY == 0:
        log()


def log() -> None:
    s = _STATS
    logger.info(
        "DRTP1_TOKCHECK rounds=%d draft_tok_mismatch=%d draft_probs_mismatch=%d commit_mismatch=%d "
        "draft_hidden_mismatch=%d/%d hidden_maxabs=%.3g",
        s["rounds"], s["tok"], s["probs"], s["out"], s["hid"], s["hid_n"], s["hid_maxabs"],
    )
