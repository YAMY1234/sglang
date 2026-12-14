"""Decode side of a hit prefix that prefill freed after its forward.

Under the prefill_complete policy with ``SGLANG_DISAGG_HIT_PREFIX_FROM_SOURCE``,
prefill frees the hit prefix [0, K) it loaded and announces K at readiness.
Decode allocates the whole prompt, asks prefill only for [K, L), and an attached
lander (an external KV cache manager) writes [0, K) from wherever the prefix
lives. The request leaves the transfer queue only once both arrived. When the
prefix cannot land, decode keeps the token prefill sampled and has prefill
compute the whole prompt again, keeping its prefix this time.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Optional, Protocol, Sequence

import msgspec
import numpy as np

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.environ import envs
from sglang.srt.mem_cache.common import kv_to_page_indices
from sglang.srt.runtime_context import get_disagg, get_parallel

if TYPE_CHECKING:
    import torch

    from sglang.srt.disaggregation.decode import DecodeRequest
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)


class HitPrefixLander(Protocol):
    """Lands a request's released hit prefix into its decode pages. Every call
    runs on the scheduler thread and must not block."""

    def start(self, req: Req, *, k_tokens: int, page_ids: np.ndarray) -> None:
        """Write [0, k_tokens) into ``page_ids`` (int64 decode page index per page)."""

    def poll(self, rid: str) -> int:
        """LAND_PENDING, LAND_DONE (visible to the next forward) or LAND_FAILED."""

    def cancel(self, rid: str) -> bool:
        """True once no read of the request can still write its pages."""


LAND_PENDING = 0
LAND_DONE = 1
LAND_FAILED = 2

# HitPrefixLanding.state; BOUND: picked, its destination not yet out.
_BOUND, _STARTED, _LANDED, _FAILED = range(4)


class HitPrefixLanding(msgspec.Struct):
    """One request's landing of [0, k_tokens), from its pick to its exit."""

    k_tokens: int
    page_ids: Optional[np.ndarray] = None
    state: int = _BOUND
    # No read can write the pages: never started, landed or cancelled.
    quiet: bool = True
    started_at: float = 0.0

    @property
    def failed(self) -> bool:
        return self.state == _FAILED


class HitPrefixLandStats(msgspec.Struct):
    """Cumulative counters of this decode rank."""

    land_started: int = 0
    landed: int = 0
    land_failed: int = 0
    recomputes: int = 0
    no_lander: int = 0
    # Scheduler loops a free or an exit waited on lander.cancel.
    cancel_waits: int = 0
    land_ms_sum: float = 0.0
    land_ms_max: float = 0.0


def kv_addressed_by_token_pages(state_types: Sequence[StateType]) -> bool:
    """A hit prefix moves as token page ids, valid for every KV buffer only when
    no window, ring or state layer group has indices of its own (DSA is paged)."""
    return set(state_types) <= {StateType.DSA}


def hit_prefix_landing_enabled(*, state_types: Sequence[StateType]) -> bool:
    if not envs.SGLANG_DISAGG_HIT_PREFIX_FROM_SOURCE.get():
        return False
    parallel = get_parallel()
    # The landing state is rank-local, so every rank of the request's attention
    # group must be this one.
    eligible = (
        get_disagg().disaggregation_decode_allocation_policy == "prefill_complete"
        and not envs.SGLANG_DISAGG_STAGING_BUFFER.get()
        and parallel.attn_tp_size == 1
        and parallel.attn_cp_size == 1
        and parallel.pp_size == 1
        and kv_addressed_by_token_pages(state_types)
    )
    if not eligible:
        logger.warning(
            "SGLANG_DISAGG_HIT_PREFIX_FROM_SOURCE is off on decode: it needs the "
            "prefill_complete policy, no staging buffer, attention TP and CP 1, "
            "PP 1 and one full-attention KV layer group"
        )
    return eligible


class HitPrefixLandings:
    """The decode queues' view of released hit prefixes and the lander."""

    def __init__(self) -> None:
        self.lander: Optional[HitPrefixLander] = None
        self.stats = HitPrefixLandStats()

    def bind(self, decode_req: DecodeRequest) -> int:
        """At the pick: the hit prefix prefill freed, to land here (0: none)."""
        k_tokens = decode_req.kv_receiver.released_prefix_len
        if k_tokens:
            decode_req.hit_prefix = HitPrefixLanding(k_tokens=k_tokens)
            # Prefill digested only what it sent.
            decode_req.req.disagg_decode_prefix_len = k_tokens
        return k_tokens

    @staticmethod
    def capture_pages(
        decode_req: DecodeRequest, row: torch.Tensor, page_size: int
    ) -> None:
        """At publish, beside the destination's own readback."""
        landing = decode_req.hit_prefix
        landing.page_ids = kv_to_page_indices(
            row[: landing.k_tokens], page_size
        ).astype(np.int64, copy=False)

    def gate(self, decode_req: DecodeRequest, poll: int) -> int:
        """The transfer poll of a request with a landing: Success only once the
        prefix landed (or failed, for the recompute), and nothing leaves while a
        read can still write its pages."""
        landing = decode_req.hit_prefix
        if (
            landing.state == _BOUND
            and poll != KVPoll.Failed
            and not decode_req.awaiting_publish
            and decode_req.pending_metadata is None
        ):
            # Its pages are as safe to write as prefill's destination now.
            self._start(decode_req)
        if landing.state == _STARTED and not landing.quiet:
            self._poll(decode_req)
        if landing.state == _STARTED and poll != KVPoll.Failed:
            return KVPoll.Transferring if poll == KVPoll.Success else poll
        if not self.quiet(decode_req):
            return KVPoll.Transferring
        return poll

    def quiet(self, decode_req: DecodeRequest) -> bool:
        """Before the request's pages are freed: cancels its reads first."""
        landing = decode_req.hit_prefix
        if landing is None or landing.quiet:
            return True
        if self.lander.cancel(decode_req.req.rid):
            landing.quiet = True
            return True
        self.stats.cancel_waits += 1
        return False

    def _start(self, decode_req: DecodeRequest) -> None:
        landing = decode_req.hit_prefix
        if self.lander is None:
            self.stats.no_lander += 1
            self._fail(decode_req)
            return
        landing.state, landing.quiet = _STARTED, False
        landing.started_at = time.perf_counter()
        self.stats.land_started += 1
        self.lander.start(
            decode_req.req, k_tokens=landing.k_tokens, page_ids=landing.page_ids
        )

    def _poll(self, decode_req: DecodeRequest) -> None:
        landing = decode_req.hit_prefix
        outcome = self.lander.poll(decode_req.req.rid)
        if outcome == LAND_DONE:
            landing.state, landing.quiet = _LANDED, True
            elapsed_ms = (time.perf_counter() - landing.started_at) * 1e3
            stats = self.stats
            stats.landed += 1
            stats.land_ms_sum += elapsed_ms
            stats.land_ms_max = max(stats.land_ms_max, elapsed_ms)
            if stats.landed % 256 == 0:
                logger.info("Hit prefix landing: %s", stats)
        elif outcome == LAND_FAILED:
            self._fail(decode_req)

    def _fail(self, decode_req: DecodeRequest) -> None:
        decode_req.hit_prefix.state = _FAILED
        self.stats.land_failed += 1
        logger.info(
            "Hit prefix of rid %s (room %s, %d tokens) did not land; "
            "prefill computes the request again",
            decode_req.req.rid,
            decode_req.req.bootstrap_room,
            decode_req.hit_prefix.k_tokens,
        )


class HitPrefixGatedKVReceiver:
    """Poll a request's transfer through its landing (HitPrefixLandings.gate)."""

    def __init__(self, decode_req: DecodeRequest, landings: HitPrefixLandings):
        self.decode_req = decode_req
        self.landings = landings

    def poll(self) -> KVPoll:
        return self.landings.gate(self.decode_req, self.decode_req.kv_receiver.poll())
