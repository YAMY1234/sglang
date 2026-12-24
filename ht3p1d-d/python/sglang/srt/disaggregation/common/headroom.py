"""SGLANG_PD_DECODE_HEADROOM: one rule for how much of a decode DP's KV headroom each
prefill instance may admit against, the decode side (publish, Atrium's keeper) and the
prefill side (admission) alike. No torch: the keeper and tests import it bare."""

from typing import Dict, Hashable, Iterable, List, Optional, Tuple

# (prefill peer, bootstrap room, KV tokens) of decode's prealloc-queue head: its first
# request no prefill admitted yet.
Head = Tuple[Hashable, int, int]
NO_ROOM = -1  # (a credit with no head grant)


def admission_tokens(req) -> int:
    """KV tokens prefill admission charges a request against its decode DP's credit."""
    return len(req.origin_input_ids)


def split_decode_headroom(
    tokens: int, peers: Iterable[Hashable], head: Optional[Head]
) -> Tuple[Dict[Hashable, Tuple[int, int, int]], int]:
    """Per prefill peer (even share, head room, head grant), and the head's shortfall.

    The head's prefill gets a grant of min(need, tokens) that only the head request may
    spend; the rest is split evenly over every peer, so the credits sum to at most
    ``tokens``. An even split alone never admits a request larger than tokens / peers
    while decode, seeing it fit, frees nothing. The shortfall, need - tokens when
    positive, is the KV decode must free before the head can be admitted."""
    peers = tuple(peers)
    grant = short = 0
    if head is not None:
        grant = min(head[2], max(tokens, 0))
        short = head[2] - grant
        if head[0] not in peers:  # (its prefill has not registered: no one to grant)
            grant = 0
    even = (tokens - grant) // len(peers) if peers else 0
    room = head[1] if grant else NO_ROOM
    return {
        p: (even, room, grant) if grant and p == head[0] else (even, NO_ROOM, 0)
        for p in peers
    }, short


def credit_fits(left: List[int], room: int, need: int) -> bool:
    """Prefill: the request (bootstrap ``room``, ``need`` KV tokens) fits its decode DP's
    credit left, [tokens, slots] or, with a head grant, [tokens, slots, head room, head
    grant]: the head spends its own grant, every other request the even share."""
    tokens = left[3] if len(left) > 3 and room == left[2] else left[0]
    return tokens >= need and left[1] >= 1


def credit_spend(left: List[int], room: int, need: int) -> None:
    """Prefill: an admitted request takes its part of the credit left (``credit_fits``)."""
    if len(left) > 3 and room == left[2]:
        del left[2:]
    else:
        left[0] -= need
    left[1] -= 1
