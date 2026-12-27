"""SGLANG_PD_DECODE_HEADROOM: one rule for how much of a decode DP's KV headroom each
prefill instance may admit against, the decode side (publish, Atrium's keeper) and the
prefill side (admission) alike. No torch: the keeper and tests import it bare."""

import math
import time
from typing import Dict, Hashable, Iterable, List, Optional, Tuple

# A not-yet-admitted request of decode's prealloc queue: (prefill peer, bootstrap room,
# KV tokens decode's own allocation test needs, KV tokens its prefill charges), in queue
# order.
Want = Tuple[Hashable, int, int, int]
WALK = 256  # (queue entries the split assigns at most)
RELEASE_TAU_S = 10.0  # (time constant of decode's release rate, SGLANG_PD_DECODE_CREDIT_SOL)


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


class ReleaseRate:
    """SGLANG_PD_DECODE_CREDIT_SOL, decode: KV tokens and requests one DP frees per second, an
    exponentially decaying average. Tokens are counted where pages return to the allocator's
    free list (``free``, the allocator's ``on_free``: a finish, a keeper drop or declined
    adopt, an abort), requests where they finish (``finish``: the slot frees even when the
    keeper keeps the pages). Once a minute: the rate it predicted against what was freed."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.t = self.win_t = clock()
        self.tokens = self.reqs = self.win_pred = 0.0
        self.win_tokens = 0

    def _age(self) -> None:
        now = self.clock()
        decay = math.exp((self.t - now) / RELEASE_TAU_S)
        self.tokens *= decay
        self.reqs *= decay
        self.t = now

    def free(self, tokens: int) -> None:
        """KV tokens back in the free list (negative: frees taken back, a retraction's)."""
        self._age()
        self.tokens += tokens / RELEASE_TAU_S
        self.win_tokens += tokens

    def finish(self) -> None:
        self._age()
        self.reqs += 1 / RELEASE_TAU_S

    def rate(self) -> Tuple[float, float]:
        decay = math.exp((self.t - self.clock()) / RELEASE_TAU_S)
        return max(0.0, self.tokens * decay), self.reqs * decay

    def minute(self) -> Optional[Tuple[float, float]]:
        """Once a minute: (tokens/s predicted at its start, tokens/s freed in it), else None."""
        now = self.clock()
        if now - self.win_t < 60:
            return None
        out = (self.win_pred, self.win_tokens / (now - self.win_t))
        self.win_t, self.win_tokens, self.win_pred = now, 0, self.rate()[0]
        return out


def release_forecast(rate: Tuple[int, int], lead_s: float) -> Tuple[int, int]:
    """Prefill: KV tokens and request slots its share of a decode DP's release rate (tokens/s,
    requests/ks) frees within ``lead_s``, its own admission-to-readiness time."""
    return int(rate[0] * lead_s), int(rate[1] * lead_s / 1000)
