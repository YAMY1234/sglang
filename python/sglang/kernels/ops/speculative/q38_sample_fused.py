"""LLSA1 keys for the verify target sampling of the compact top-k branch (MK1l TP1 decode tail).

SGLANG_Q38_SAMPLE_TOPK=1 (T1): the compact support's top-k comes from ``logits_topk`` V2 (two Triton launches)
instead of flashinfer ``top_k(sorted=True)`` + sort + gather. The values are the same bits in the same descending
order; ids come in stable order (equal values to the lower index), where the stock ``deterministic=False`` order of
tied values is not reproducible itself.

SGLANG_Q38_SAMPLE_FUSED (T2): 1 = clamp, ``probs / q`` (div.rn), the row argmax (lowest index among the maxima, as
``row_argmax``) and the id gather in one launch, with the exponential draw issued before the support is built on a
side stream (the same torch call: generator, shape and offset unchanged, so the same draw). 2 = the fused kernel with
the draw in place. Only on the unseeded Gumbel path (coins None, SGLANG_OPT_USE_GUMBEL_SAMPLE on).

Both are read per call (q38_ab arms); eagle_post_verify_graphs keys its graphs on ``graph_key()``.
"""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

TOPK = os.environ.get("SGLANG_Q38_SAMPLE_TOPK", "0") == "1"
FUSED = int(os.environ.get("SGLANG_Q38_SAMPLE_FUSED", "0") or 0)
_DUMP = os.environ.get("SGLANG_Q38_SAMPLE_DUMP", "")  # dir: eager calls save their logits (real-logit check)
_DUMP_MAX = int(os.environ.get("SGLANG_Q38_SAMPLE_DUMP_MAX", "24"))
_dumped = 0
_side: dict = {}
_seen: set = set()
_ROWS_PER_PROGRAM = 16


_gdn = None


def graph_key() -> tuple:
    global _gdn
    if _gdn is None:
        from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode

        _gdn = gdn_replayssm_spec_decode
    return TOPK, FUSED, _gdn._COMMIT_CTAS, _gdn._COMMIT_BW, _gdn._BW_CFG


def topk_applies(logits: torch.Tensor, k: int) -> bool:
    from sglang.kernels.ops.sampling.logits_topk import logits_topk_applies

    return TOPK and logits_topk_applies(logits, k)


def fused_applies(coins) -> bool:
    from sglang.srt.environ import envs

    return FUSED != 0 and coins is None and envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.get()


def note(rows: int, k: int, topk: bool, fused: bool) -> None:
    key = (rows, k, topk, FUSED if fused else 0)
    if key not in _seen:
        _seen.add(key)
        logger.info("Q38_SAMPLE_FUSED engaged rows=%d k=%d topk=%d fused=%d", rows, k, int(topk), key[3])


def maybe_dump(logits: torch.Tensor, sampling_info, batch_size: int, width: int, k: int) -> None:
    global _dumped
    if not _DUMP or _dumped >= _DUMP_MAX or torch.cuda.is_current_stream_capturing():
        return
    os.makedirs(_DUMP, exist_ok=True)
    path = os.path.join(_DUMP, "pv-%d-%05d.pt" % (os.getpid(), _dumped))
    torch.save(
        dict(
            logits=logits.detach().float().cpu(),
            temperatures=sampling_info.temperatures.detach().cpu(),
            top_ks=sampling_info.top_ks.detach().cpu(),
            top_ps=sampling_info.top_ps.detach().cpu() if sampling_info.top_ps is not None else None,
            need_top_p=bool(getattr(sampling_info, "need_top_p_sampling", False)),
            batch_size=batch_size,
            width=width,
            k=k,
        ),
        path,
    )
    _dumped += 1


def draw_exponential(rows: int, k: int, device: torch.device):
    """q [rows, k] fp32 ~ Exp(1) from the default generator, as fast_sample's draw (one exponential_ on a fresh
    [rows, k] buffer); with FUSED 1 it runs on a side stream: join() before reading q."""
    q = torch.empty((rows, k), dtype=torch.float32, device=device)
    if FUSED != 1:
        q.exponential_(1.0)
        return q, None
    side = _side.get(device)
    if side is None:
        side = _side[device] = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        q.exponential_(1.0)
    return q, side


@triton.jit
def _fused_sample_kernel(P, Q, IDS, OUT, rows, K, SP, SQ, SI, TINY: tl.constexpr, BR: tl.constexpr,
                         BK: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.arange(0, BK)
    m = (r[:, None] < rows) & (c[None, :] < K)
    p = tl.load(P + r[:, None] * SP + c[None, :], m, 0.0)
    q = tl.load(Q + r[:, None] * SQ + c[None, :], m, 1.0)
    s = tl.div_rn(p, tl.maximum(q, TINY))
    s = tl.where(m, s, float("-inf"))
    best = tl.max(s, 1)
    # lowest index among the maxima (row_argmax's order)
    j = tl.min(tl.where(s == best[:, None], c[None, :], BK), 1)
    j = tl.minimum(j, K - 1)
    rm = r < rows
    tok = tl.load(IDS + r * SI + j, rm)
    tl.store(OUT + r, tok, rm)


def sample(support_ids: torch.Tensor, support_probs: torch.Tensor, q: torch.Tensor, side) -> torch.Tensor:
    """fast_sample's Gumbel draw on every compact support row, then the row's id: [B, F] like _sample_from_support."""
    ids = support_ids.flatten(0, 1).contiguous()
    probs = support_probs.flatten(0, 1).contiguous()
    rows, k = probs.shape
    assert probs.dtype == torch.float32 and q.shape == (rows, k)
    if side is not None:
        torch.cuda.current_stream(q.device).wait_stream(side)
    out = torch.empty((rows,), dtype=ids.dtype, device=ids.device)
    _fused_sample_kernel[(triton.cdiv(rows, _ROWS_PER_PROGRAM),)](
        probs, q, ids, out, rows, k, probs.stride(0), q.stride(0), ids.stride(0),
        TINY=torch.finfo(torch.float32).tiny, BR=_ROWS_PER_PROGRAM, BK=triton.next_power_of_2(k), num_warps=2,
    )
    return out.view(support_ids.shape[:2])
