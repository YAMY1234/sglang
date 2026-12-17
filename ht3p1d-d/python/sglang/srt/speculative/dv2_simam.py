"""dv2 SIMAM (DV2R131.1, 12-01 PST, Claude Code; VR200 internal; RIG ONLY; SGLANG_DV2_SIMAM, default off).

The forced-acceptance simulator (SGLANG_SIMULATE_ACC_LEN, real-draft-token mode) at T=1, where the accept branch leaves no target
argmax: apply_dflash_simulated_acceptance takes torch.argmax over every verify row ([bs x block, vocab]) and then reads one column of
it (the forced bonus position). This path draws the forced length first, takes the argmax of that one row of each request, and
runs the DCTX one-launch kernel (dv2_sim_accept), which also writes new_seq_lens. Outputs equal the eager path bit for bit (same
rows, same tie rule: torch.argmax keeps the first maximal index) and the host RNG stream is the same (one draw a round).
Simulator only: served traffic never forces acceptance, so served outputs and numerics are untouched.
"""
import os

import torch

from sglang.srt.speculative.dv2_dctx import dv2_sim_accept, dv2_sim_covered

DV2_SIMAM = os.environ.get("SGLANG_DV2_SIMAM", "0").strip() == "1"
_MUT = int(os.environ.get("SGLANG_DV2_SIMAM_MUT", "0"))  # unit mutants only (1: argmax of the next row)


def dv2_simam_accept(*, candidates, next_token_logits, accept_len, commit_lens, bonus, out_tokens, prefix_lens, draw, mut=None):
    """Returns new_seq_lens (prefix_lens + forced commit) when the layout is covered, else None WITHOUT drawing (the caller keeps
    its eager path and its own single draw). ``draw`` returns the forced commit length (one host RNG draw)."""
    mut = _MUT if mut is None else mut
    if prefix_lens is None or next_token_logits is None or candidates.dim() != 2 or next_token_logits.dim() != 2:
        return None
    bs, block = candidates.shape
    if next_token_logits.shape[0] != bs * block or next_token_logits.stride(1) != 1 or prefix_lens.dim() != 1:
        return None
    tp = torch.empty((bs, block), dtype=torch.int64, device=candidates.device)
    nsl = torch.empty_like(prefix_lens)
    if not dv2_sim_covered(candidates=candidates, target_predict=tp, accept_len=accept_len, commit_lens=commit_lens, bonus=bonus,
                           out_tokens=out_tokens, prefix_lens=prefix_lens, new_seq_lens_out=nsl):
        return None
    fc = int(draw())
    if not 1 <= fc <= block:
        raise RuntimeError(f"SIMAM: forced commit length {fc} outside [1, {block}]")
    fa = fc - 1
    col = min(fa + 1, block - 1) if mut == 1 else fa
    rows = next_token_logits.view(bs, block, next_token_logits.shape[1])[:, col]
    tp[:, fa].copy_(torch.argmax(rows, dim=-1))
    if not dv2_sim_accept(candidates=candidates, target_predict=tp, accept_len=accept_len, commit_lens=commit_lens, bonus=bonus,
                          out_tokens=out_tokens, prefix_lens=prefix_lens, new_seq_lens_out=nsl, forced_commit_len=fc):
        raise RuntimeError("SIMAM: dv2_sim_accept declined a covered layout after the draw")
    return nsl
