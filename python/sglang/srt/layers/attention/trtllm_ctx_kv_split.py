"""Choose multi-CTA generation for a small query over a long prefix.
The context kernel cannot split KV and the generation grid must fit one wave."""

from __future__ import annotations

import math
from typing import Sequence

# Sm107a FP8 context cubins are Q256Kv128: one CTA per 256 query rows per head.
CONTEXT_TILE_Q = 256
# Sm107a FP8 generation cubins used here are Q128 GroupedKeepsAb: 128 (token x head) rows.
GEN_TILE_ROWS = 128


def few_q_tiles(
    q_lens: Sequence[int],
    prefix_lens: Sequence[int],
    *,
    num_q_heads: int,
    sm_count: int,
    max_waves: float = 0.5,
    min_prefix: int = 16384,
    tile_q: int = CONTEXT_TILE_Q,
    gen_tile_rows: int = GEN_TILE_ROWS,
) -> bool:
    """True when the stock context launch is latency-bound and the generation kernels
    would split KV:
      * the context launch has fewer than ``max_waves`` waves of CTAs
        (sum ceil(q / tile_q) x q heads),
      * the generation grid, batch x ceil(max_q x q heads / gen_tile_rows), fits in one
        wave (beyond that it runs without a KV split and is slower than the context kernel),
      * some sequence has at least ``min_prefix`` cached tokens."""
    if not q_lens or len(q_lens) != len(prefix_lens):
        return False
    q_lens = [int(q) for q in q_lens]
    ctas = sum(math.ceil(q / tile_q) * num_q_heads for q in q_lens)
    gen_tiles = len(q_lens) * math.ceil(max(q_lens) * num_q_heads / gen_tile_rows)
    return (
        ctas < max_waves * sm_count
        and gen_tiles <= sm_count
        and max(int(p) for p in prefix_lens) >= min_prefix
    )
