"""SGLANG_PD_DECODE_HEADROOM: one rule for how much of a decode DP's KV headroom each
prefill instance may admit against, the decode side (publish, Atrium's keeper) and the
prefill side (admission) alike. No torch: the keeper and tests import it bare."""

from typing import Dict, Hashable, Iterable, List, Tuple

# A not-yet-admitted request of decode's prealloc queue: (prefill peer, bootstrap room,
# KV tokens decode's own allocation test needs, KV tokens its prefill charges), in queue
# order.
Want = Tuple[Hashable, int, int, int]
WALK = 256  # (queue entries the split assigns at most)


def admission_tokens(req) -> int:
    """KV tokens prefill admission charges a request against its decode DP's credit."""
    return len(req.origin_input_ids)


def split_decode_headroom(
    tokens: int, slots: int, peers: Iterable[Hashable], wants: Iterable[Want]
) -> Tuple[Dict[Hashable, Tuple[int, int, Tuple[Tuple[int, int], ...]]], int]:
    """Per prefill peer (tokens, slots, ((bootstrap room, tokens), ...)), and the head's
    shortfall. Decode's not-yet-admitted requests, in queue order, each with its need
    (what decode's own allocation test takes for it) and its grant (what its prefill
    charges, at most the need): one the even share (tokens // peers) admits stays with
    its prefill's own order; one it cannot admit has its need and a slot bound to it at
    its prefill, sent as its grant, while that leaves the even share at least the
    largest request ahead of it and a slot for those. The first one gets its need capped
    at ``tokens`` (held for it until decode frees what it lacks, the shortfall; its
    grant is short by as much, so its prefill waits). The rest is split evenly, slots
    rounded up as before. Token credits sum to at most ``tokens``. (An even split alone
    admits nothing above tokens / peers.)"""
    peers = tuple(peers)
    n = len(peers)
    bound = {p: [] for p in peers}
    short = keep = 0
    for i, (peer, room, need, grant) in enumerate(wants):
        if i == 0:
            short = max(0, need - tokens)
        elif i >= WALK or need > tokens:
            break
        if slots < 1:
            break
        if n and not short and need <= tokens // n:
            keep = max(keep, need)  # its prefill admits it from the even share
            continue
        if i and slots < 2:
            break  # the last slot stays with the requests ahead
        if n and not short and (tokens - need) // n < keep:
            break  # never push the even share below a request ahead
        if peer in bound:
            bound[peer].append((room, max(0, grant - short)))
            tokens, slots = tokens - need + short, slots - 1
        if short:
            tokens = 0  # (all held for the first one, even before its prefill is known)
            break
    even, each = (tokens // n, -(-slots // n)) if n else (0, 0)
    return {p: (even, each, tuple(bound[p])) for p in peers}, short


def credit_fits(left: List, room: int, need: int) -> bool:
    """Prefill: the request (bootstrap ``room``, ``need`` KV tokens) fits its decode DP's
    credit left, [tokens, slots] or, with grants bound to requests, [tokens, slots,
    {room: tokens}]: a bound request spends its own grant, every other one the even
    share."""
    if len(left) > 2 and room in left[2]:
        return left[2][room] >= need
    return left[0] >= need and left[1] >= 1


def credit_spend(left: List, room: int, need: int) -> None:
    """Prefill: an admitted request takes its part of the credit left (``credit_fits``)."""
    if len(left) > 2 and room in left[2]:
        del left[2][room]
    else:
        left[0] -= need
        left[1] -= 1
