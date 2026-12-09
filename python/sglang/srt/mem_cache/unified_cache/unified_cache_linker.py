"""Direct L3 support for :class:`UnifiedRadixCache`.

Links the cache's device pools straight to an external KV store, with no host
tier in between. The transport contract and tree-side wrapper live here, while
each backend owns its device-pool layout and physical I/O.

* :class:`UnifiedCacheLinker` -- the transport interface a backend implements.
* :class:`UnifiedCacheLinkerWrapper` -- the tree-side flow that drives it. The
  cache owns one as a plain attribute, keeping the whole external-cache path out
  of the main tree file.

The tree only needs a handful of guarded hooks:

* ``match_prefix``      -> :meth:`UnifiedCacheLinkerWrapper.match`
* ``_prefetch_kvcache`` -> full-layer device prefetch before admission
* ``init_load_back``    -> :meth:`UnifiedCacheLinkerWrapper.load_back`
* ``check_hicache_events`` -> full-layer prefetch publication before admission
* ``BackupKV`` actions  -> :meth:`UnifiedCacheLinkerWrapper.offload_nodes`

A layer-wise load lands in device slots private to the loading request and joins the tree
only when that request inserts it like any computed KV. A failed load therefore
reaches nothing but its own requests, which the scheduler aborts.
Prefetch publishes complete KV before admission and recomputes failed reads.
"""

from __future__ import annotations

import hashlib
import json
import logging
import signal
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple, Optional

import psutil
import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefParams,
    InsertParams,
    MatchResult,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import (
    ComponentType,
    ExternalLinkerLoadPhase,
    LinkerTransferPhase,
    TreeComponent,
)
from sglang.srt.mem_cache.utils import get_storage_hash_str, hash_str_to_int64
from sglang.srt.runtime_context import get_disagg
from sglang.srt.session.streaming_session import is_virtual_node
from sglang.srt.utils import get_device_module
from sglang.srt.utils.cudacore_pyspy_dump_utils import pyspy_dump_schedulers

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)
device_module = get_device_module()


class PPPrefetchConsensus(dict):
    """PP prefill: a transfer consensus ``{rid: failed}`` that carries the
    linker prefetch round in ``prefetch``, outside the rid mapping."""

    def __init__(self, transferred, prefetch):
        super().__init__(transferred)
        self.prefetch = prefetch


# PP prefill votes: (seq, ident, kind, landed, end); kind is one of these.
PP_VOTE_STOPPED = 0  # this rank's read stopped: landed or not, prefix end
PP_VOTE_CANCEL = 1  # this stage ended the prefetch (released, superseded)
# Leader admit: this stage's read had not landed, at stage 0's prefix end, at its
# fence in the admit round; stage 0 retracts the admission.
PP_VOTE_FAILED = 2


def _rid_hash(rid: str) -> int:
    digest = hashlib.blake2b(rid.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


def _prefetch_digest(hashes: list[str]) -> int:
    """The tokens a prefetch restores: the store's chained hash of its lookup
    key's last page covers every token id (and namespace) up to that page."""
    return hash_str_to_int64(hashes[-1])


_EXTERNAL_LINKER_SUPPORTED_COMPONENTS = frozenset(
    {
        ComponentType.FULL,
        ComponentType.SWA,
        ComponentType.MAMBA,
    }
)


class LayerWiseLoadCounter:
    """CPU completion counter compatible with KV pools' layer wait hook.

    A failed layer does not raise into the forward that waits on it: the
    forward runs on whatever the slots hold, and :meth:`finish` reports the
    failure afterwards so the scheduler can abort the loading requests before
    their output is used.
    """

    def __init__(
        self,
        num_layers: int,
        on_layer_ready: Optional[Callable[[int, int], None]] = None,
    ):
        self.num_layers = num_layers
        self.on_layer_ready = on_layer_ready
        self.producer_index = -1
        self.consumer_index = -1
        self.futures: dict[int, list[Future]] = {}

    def update_producer(self) -> int:
        self.producer_index += 1
        self.futures[self.producer_index] = [Future() for _ in range(self.num_layers)]
        return self.producer_index

    def set_consumer(self, index: int) -> None:
        self.consumer_index = index

    def complete(self, index: int, layer: int) -> None:
        self.futures[index][layer].set_result(None)

    def fail(self, index: int, error: BaseException) -> None:
        for future in self.futures.get(index, ()):
            if not future.done():
                future.set_exception(error)

    def wait_until(self, threshold: int) -> None:
        index = self.consumer_index
        futures = self.futures.get(index)
        if futures is None:
            return
        # Blocks until the layer resolves; a failure is reported by finish().
        futures[threshold].exception()
        # Runs on failure too: an MLA dedup source must still issue the layer
        # broadcast its peers are waiting for.
        if self.on_layer_ready is not None:
            self.on_layer_ready(index, threshold)

    def finish(self, index: int) -> bool:
        """Wait for every layer of batch ``index``; True when all of them landed."""
        futures = self.futures.get(index)
        if futures is None:
            return True
        # Wait before dropping the entry: the load thread still completes the
        # layers the forward never waited on through it.
        landed = all(future.exception() is None for future in futures)
        del self.futures[index]
        return landed

    def reset(self) -> None:
        self.producer_index = -1
        self.consumer_index = -1
        self.futures.clear()


class TransferReady(NamedTuple):
    events: list[torch.cuda.Event]

    def synchronize(self) -> None:
        for event in self.events:
            event.synchronize()

    def wait(self, stream: torch.cuda.Stream) -> None:
        for event in self.events:
            stream.wait_event(event)


class UnifiedCacheLinker(ABC):
    """External KV store reached directly from the device pools.

    Out-of-tree linkers are constructed per worker as
    ``Linker(server_args, params, components=..., extra_config=..., forward_stream=...)``.
    Store ``forward_stream`` and use ``record_transfer_ready()`` to gate loads
    and offloads. ``layer_done_counter`` provides ``set_consumer(index)`` and
    ``wait_until(layer)``. Report completion only after device copies finish.
    """

    layer_done_counter: object
    pools: dict[PoolName, object]
    load_mode = "layer_wise"
    prefetch_policy = "timeout"
    # None when the current stream is the only one using the pages.
    forward_stream: Optional[torch.cuda.Stream] = None

    def record_transfer_ready(self) -> TransferReady:
        """Record what a transfer waits on before it touches device pages.

        The current stream computed the page indices; under read-done the
        forward in flight may still use those pages, including freed ones.
        """
        indices_ready = device_module.Event()
        indices_ready.record()
        events = [indices_ready]
        if self.forward_stream is not None:
            forward_done = device_module.Event()
            forward_done.record(self.forward_stream)
            events.append(forward_done)
        return TransferReady(events)

    def prefetch(
        self, transfers: list[PoolTransfer], *, rid: Optional[str] = None
    ) -> Future[bool] | None:
        """Read all layers for request ``rid``; the future completes after all
        device writes stop."""
        return None

    @abstractmethod
    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        """Return every prefix length (in pages) that is fully restorable.

        A length is included only when *all* pools satisfy their hit policy at
        that exact boundary (contiguous prefix pools, plus each trailing-window
        pool's window ending there). Trailing-window state (SWA / compress
        state) only exists at offloaded node boundaries, so the set is sparse
        and generally non-contiguous -- returning just the local maximum would
        let the tree pick a length that is invalid on another rank.

        Local to this rank; the tree intersects the sets across ranks.
        """

    @abstractmethod
    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        """Queue a load into the given device indices.

        The transfer is executed by the next ``start_layer_wise_loading`` call,
        not here.
        """

    @abstractmethod
    def start_layer_wise_loading(self) -> int:
        """Start queued loads and return the layer-counter consumer index."""

    @abstractmethod
    def finish_layer_wise_loading(self, counter_index: int) -> bool:
        """Wait until the batch started as ``counter_index`` stops writing to
        device memory; True when every layer landed."""

    @abstractmethod
    def cancel_queued_load(self, rid: str) -> bool:
        """Cancel a load that has not started yet."""

    @abstractmethod
    def offload(
        self, transfers: list[PoolTransfer], session_id: Optional[str] = None
    ) -> bool:
        """Queue every transfer for atomic persistence.

        ``session_id`` names the session whose insert produced the transfers,
        when known; backends may attribute the stored objects to it.
        """

    @abstractmethod
    def num_completed_offloads(self) -> int:
        """Return the number of completed offloads waiting to be consumed."""

    @abstractmethod
    def pop_completed_offload(self) -> bool:
        """Consume the oldest completed offload and return its result."""

    @abstractmethod
    def reset(self) -> None:
        """Quiesce all transfers and reset backend state before returning."""

    @abstractmethod
    def close(self) -> None:
        """Quiesce all transfers and release backend resources."""


class ExternalCacheHitMarker(NamedTuple):
    """What ``match`` found in the external store, consumed by ``load_back``.

    ``tail_hashes`` are the per-page storage hashes of the restorable tail,
    starting at ``device_hit_len``.
    """

    tail_hashes: list[str]
    device_hit_len: int


@dataclass
class _ExternalCachePrefetch:
    key: RadixKey
    anchor_node_id: NodeId
    anchor_lock: DecLockRefParams
    component_transfers: list[tuple[TreeComponent, PoolTransfer]]
    future: Future[bool] | None = None
    timeout_s: float = 0.0
    wait_started: float | None = None
    discard: bool = False
    # PP: creation order (the same on every stage), and a local refusal that
    # stage 0 turns into the end of the wait on every stage. A miss is kept
    # (declined) so that every stage creates the same prefetches.
    seq: int = 0
    declined: bool = False
    miss: bool = False
    # PP: (rid hash, attempt, try, key digest), the same on every stage; this
    # stage's reason to end it, voted to stage 0 (only stage 0 decides, and
    # sets discard); this rank's stopped vote sent; creation time.
    ident: tuple[int, int, int, int] = (0, 0, 0, 0)
    cancel: Optional[str] = None
    voted_stop: bool = False
    created_t: float = 0.0
    # Stage 0 wall-clock trace: first blocked admission poll, own read stopped.
    blocked_t: float | None = None
    read_done_t: float | None = None
    # Leader admit: a provisional read's pages are in its request's row (the
    # request frees them), not owned by this state; a stage reported it not
    # landed at its fence (stage 0); retracted, its request not yet requeued;
    # discarded (before or after its admission), its pages held until every
    # stage's read is quiet, with no time bound (warned once past its deadline).
    taken: bool = False
    fence_failed: bool = False
    retracted: bool = False
    quarantined: bool = False
    quarantine_warned: bool = False

    def mark_read_done(self, _future: Future) -> None:
        self.read_done_t = time.time()


class _PendingOffload(NamedTuple):
    lock_node_id: NodeId
    lock_params: DecLockRefParams
    publish_node_ids: list[NodeId]


class UnifiedCacheLinkerWrapper:
    """Drives an external KV store on behalf of one :class:`UnifiedRadixCache`."""

    # PP prefill: a prefetch still out this long after it was posted fail-stops.
    # A total since it was posted, not time without progress: a wait_complete
    # read that is still making progress at 300 s is stopped as well.
    PP_STALL_S = 300.0
    # The supervisor's SIGQUIT goes this long after its stall line, fixed: the
    # py-spy dump runs meanwhile and gets no more (the native watchdog: 5 s).
    PP_STALL_EXIT_DELAY_S = 10.0
    # PP leader admit: a stage's fence polls its read this often, for at most
    # its last round's period, and never longer than this (about one vote round
    # trip without leader admit).
    PP_ADMIT_FENCE_POLL_S = 50e-6
    PP_ADMIT_FENCE_MAX_S = 0.5
    # PP prefill: the scheduler whose gracefully_exit the supervisor reads,
    # handed over by the PD prefill PP loop.
    pp_scheduler = None

    def __init__(
        self,
        cache: UnifiedRadixCache,
        cache_linker: UnifiedCacheLinker,
    ):
        unsupported = set(cache.tree_components) - _EXTERNAL_LINKER_SUPPORTED_COMPONENTS
        if unsupported:
            names = ", ".join(
                component.name for component in sorted(unsupported, key=int)
            )
            raise ValueError(
                "External cache linker supports only Full, SWA and Mamba tree "
                f"components; unsupported: {names}"
            )

        self.cache = cache
        self.cache_linker = cache_linker
        self.load_mode = cache_linker.load_mode
        if (
            self.load_mode == "prefetch"
            and cache.pp_size > 1
            and get_disagg().disaggregation_mode == "null"
        ):
            raise ValueError(
                "External linker prefetch with PP>1 requires a PD server: the "
                "stages finish prefetches through the PD prefill loop's consensus."
            )
        swa = cache.components.get(ComponentType.SWA)
        # A store without SWA pages tombstones restored tails instead.
        self._skip_swa = swa is not None and PoolName.SWA not in cache_linker.pools
        self._components = tuple(
            component
            for component in cache._components_tuple
            if not (self._skip_swa and component is swa)
        )
        # rid -> what match found, consumed by the next init_load_back.
        self.hit_markers: dict[str, ExternalCacheHitMarker] = {}
        self.prefetches: dict[CacheRequestHandle, _ExternalCachePrefetch] = {}
        self.next_prefetch_seq = 0
        # PP prefill (see pp_prefetch_round): prefetches a newer try of their
        # request replaced, by seq, until freed; stage 0's votes of stages
        # k >= 1 by seq, and those received since its last round; a stage's
        # votes not yet sent; stage 0's round number.
        self.pp_replaced: dict[
            int, tuple[CacheRequestHandle, _ExternalCachePrefetch]
        ] = {}
        self.pp_stage_votes: dict[int, dict[int, tuple[int, int, int]]] = {}
        self.pp_inbox: list[tuple[int, tuple]] = []
        self.pp_outbox: list[tuple] = []
        self.pp_round = 0
        self.prefetch_late_votes = 0
        # PP last stage: votes of rounds the release ring did not take yet.
        self.pp_held_votes: list[tuple[int, tuple]] = []
        # PP leader admit, set by the store's install: stage 0 fixes the admit
        # round alone and no stage votes on a read it publishes (_pp0_lead,
        # _pp_fence). Until the retract path exists it runs only with
        # pp_admit_failstop (an experiment switch, never merged): a stage whose
        # read has not landed when stage 0's publish reaches it stops.
        self.pp_leader_admit = False
        self.pp_admit_failstop = False
        self.pp_leader_admits = 0
        self.pp_admit_fence_waits = 0
        self.pp_admit_fence_us = 0
        self.pp_admit_failstops = 0
        # This stage's last round start and period (the fence's cap).
        self.pp_round_t: Optional[float] = None
        self.pp_round_s = 0.0
        # Leader admit: an admitted read is provisional until stage 0 confirms
        # it in round E, once the release ring brought back a round >= its admit
        # round D (every stage's notice for D is in by then). Its pages go to
        # the request as a private tail and enter the tree only after E; the
        # request sends no KV before E. Seq -> (request, state, D); request ->
        # seq; requests whose last KV send waits for E; stage 0's newest ring
        # round.
        self.pp_provisional: dict[
            int, tuple[CacheRequestHandle, _ExternalCachePrefetch, int]
        ] = {}
        self.pp_handoffs: dict[CacheRequestHandle, int] = {}
        self.pp_deferred_sends: dict[CacheRequestHandle, Req] = {}
        self.pp_ring_round = 0
        self.pp_confirmed_sends: list[Req] = []
        # Taken provisional reads' requests by seq; retracted ones to requeue.
        self.pp_taken_reqs: dict[int, Req] = {}
        self.pp_retracts: list[Req] = []
        self.pp_admit_confirms = 0
        self.pp_admit_retracts = 0
        self.pp_admit_fence_fails = 0
        self.pp_admit_deferred_sends = 0
        # PP prefill: what the stall supervisor reads (see _pp_supervise): the
        # oldest prefetch out, as (created_t, seq, rid), and the shutdown flag
        # of the last round (pp_scheduler gives the live one).
        self.pp_oldest: Optional[tuple[float, int, str]] = None
        self.pp_shutting_down = False
        self.pp_supervisor_stop = threading.Event()
        if self.load_mode == "prefetch" and cache.pp_size > 1:
            self.pp_parent = psutil.Process().parent()
            threading.Thread(
                target=self._pp_supervise, name="pp-prefetch-supervisor", daemon=True
            ).start()
        # Stage 0 traces each prefetch's admission wait (LINKER_PREFETCH_* lines).
        self.trace_prefetch = self.load_mode == "prefetch" and cache.pp_rank == 0
        self.prefetch_discard_after_landed = 0
        self.prefetch_pp_stages_differ = 0
        # Requests loading in the batch being built, then its counter index once
        # the batch starts; finish_loads consumes both after its forward.
        self.inflight_load_rids: list[str] = []
        # Loaded tails stay outside the tree until their forward completes.
        self.private_load_indices: dict[str, torch.Tensor] = {}
        self.inflight_load_index = -1
        # Offloads in flight, each holding a lock on its node until it lands.
        self.pending_offloads: list[_PendingOffload] = []
        # Page-aligned radix-key prefix excluded from offload during an insert.
        self.offload_skip_prefix_len = 0

        cache.tree_core.enable_external_cache_linker = True
        cache.write_through_threshold = 1

    @property
    def layer_done_counter(self) -> object:
        return self.cache_linker.layer_done_counter

    def has_hit(self, rid: str) -> bool:
        return rid in self.hit_markers

    # ---- match: probe the remote store and report host_hit_length ----

    def match(self, key: RadixKey, req: Req, result: MatchResult) -> MatchResult:
        cache = self.cache
        key, _ = key.maybe_to_bigram_view(cache.tree_core.is_eagle)
        page = cache.page_size
        device_hit_len = result.device_prefix_len
        if self.load_mode == "prefetch":
            # Prefetch is issued on enqueue; only completed GPU KV is matchable.
            if self.pp_handoffs:
                return self._pp_handoff_match(key, req, result)
            return result
        if device_hit_len >= len(key):
            return result

        tail_hashes = self._tail_hashes(key, result, device_hit_len)
        if not tail_hashes:
            return result

        lookup_transfers = []
        for component in self._components:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.LOOKUP, None, tail_hashes
            )
            if transfer is None:
                return result
            lookup_transfers.append(transfer)
        by_pool = {transfer.name: transfer for transfer in lookup_transfers}

        # Tail-relative: page 0 of `tail_hashes` is the first uncached page.
        hit_pages = self._sync_restorable_prefix(
            self.cache_linker.lookup(req.rid, lookup_transfers),
            num_pages=len(tail_hashes),
            device_hit_pages=0,
        )
        if hit_pages == 0:
            return result
        hit_tokens = hit_pages * page

        swa_transfer = by_pool.get(PoolName.SWA)
        swa_host_hit_length = (
            min(len(swa_transfer.keys), hit_pages) * page
            if swa_transfer is not None
            else 0
        )
        # Mamba keeps a single state slot per node, so a hit is worth one slot.
        mamba_host_hit_length = 1 if PoolName.MAMBA in by_pool else 0

        self.hit_markers[req.rid] = ExternalCacheHitMarker(
            tail_hashes=list(tail_hashes[:hit_pages]),
            device_hit_len=device_hit_len,
        )
        return result._replace(
            last_host_node=result.best_match_node,
            host_hit_length=hit_tokens,
            swa_host_hit_length=max(result.swa_host_hit_length, swa_host_hit_length),
            mamba_host_hit_length=max(
                result.mamba_host_hit_length, mamba_host_hit_length
            ),
        )

    def prefetch(self, req: Req) -> bool:
        """Stage a queued request; publish only after all ranks succeed.

        True when this rank now has a posted, undecided read for the request
        (this call's or an earlier one's); False when none is outstanding (a
        miss, a declined read, or nothing to read). PP: a later call replaces
        a decided prefetch or an undecided miss with a new try (new seq); the
        stages make the same calls, so they replace alike.
        """
        if self.load_mode != "prefetch":
            return False
        request = req.cache_request_handle
        for previous in self.prefetches:
            if previous.rid == request.rid and previous != request:
                self._cancel_prefetch(previous, "superseded")
        if self.cache.disable:
            return False
        tries = 0
        old = self.prefetches.get(request)
        if old is not None:
            if self.cache.pp_size == 1 or not (
                old.discard or (old.miss and old.future is None)
            ):
                return old.future is not None and not (
                    old.declined or old.discard or old.cancel
                )
            self._cancel_prefetch(request, "superseded")
            self.pp_replaced[old.seq] = (request, self.prefetches.pop(request))
            tries = old.ident[2] + 1
        req.init_next_round_input(self.cache, cow_mamba=False)
        if is_virtual_node(req.last_node) or req.positional_embed_overrides is not None:
            return False
        page = self.cache.page_size
        key = RadixKey(
            req.full_untruncated_fill_ids,
            extra_key=req.extra_key,
            cache_salt=req.cache_salt,
            is_bigram=self.cache.tree_core.is_eagle,
            limit=req._compute_max_prefix_len(len(req.full_untruncated_fill_ids)),
        ).page_aligned(page)
        start = req.prefix_len
        last_hash = self.cache.get_last_hash_value(req.last_node)
        if len(key) <= start or (start and last_hash is None):
            return False
        hashes = get_storage_hash_str(key[start:], last_hash, page_size=page)
        lookups = [
            c.build_external_linker_transfer(LinkerTransferPhase.LOOKUP, None, hashes)
            for c in self._components
        ]
        if any(t is None for t in lookups):
            return False
        try:
            # TODO: Run storage lookup asynchronously to avoid blocking scheduling.
            restorable = self.cache_linker.lookup(req.rid, lookups)
        except Exception:
            logger.warning("External linker prefetch lookup failed", exc_info=True)
            restorable = []
        pages = self._sync_restorable_prefix(
            restorable, num_pages=len(hashes), device_hit_pages=0
        )
        # PP: each stage asks its own store, so only the request and the tree
        # (the same on every stage) decide which prefetches exist.
        if not pages and self.cache.pp_size == 1:
            return False
        end = start + pages * page
        state = _ExternalCachePrefetch(
            key[:end],
            req.last_node,
            self.cache.inc_lock_ref(req.last_node).to_dec_params(),
            [],
            timeout_s=self.cache.prefetch_timeout_base
            + len(hashes) * self.cache.prefetch_timeout_per_page,
            seq=self.next_prefetch_seq,
            declined=not pages,
            miss=not pages,
        )
        if self.cache.pp_size > 1:
            state.ident = (
                _rid_hash(request.rid),
                request.attempt_id,
                tries,
                _prefetch_digest(hashes),
            )
            state.created_t = time.perf_counter()
            if self.pp_oldest is None:
                self.pp_oldest = (state.created_t, state.seq, request.rid)
        self.next_prefetch_seq += 1
        self.prefetches[request] = state
        if not pages:
            return False
        try:
            for component in self._components:
                transfer = component.build_external_linker_transfer(
                    LinkerTransferPhase.LOAD, None, hashes[:pages]
                )
                if transfer is None:
                    break
                state.component_transfers.append((component, transfer))
            if len(state.component_transfers) == len(self._components):
                state.future = self.cache_linker.prefetch(
                    [t for _, t in state.component_transfers], rid=req.rid
                )
                if state.future is not None and self.trace_prefetch:
                    state.future.add_done_callback(state.mark_read_done)
        except Exception:
            logger.warning("External linker prefetch submission failed", exc_info=True)
        accepted = torch.tensor([state.future is not None], dtype=torch.int)
        self.cache._all_reduce_attn_groups(accepted, torch.distributed.ReduceOp.MIN)
        if not accepted.item():
            if self.cache.pp_size > 1:
                state.declined = True
                if state.future is not None:
                    state.future.cancel()
                return False
            self._cancel_prefetch(request, "declined")
            self.check_prefetch_events()
            return False
        return True

    def check_prefetch_progress(self, request: CacheRequestHandle) -> bool:
        state = self.prefetches.get(request)
        if state is None or state.discard:
            return True
        policy = self.cache.prefetch_stop_policy
        if policy == "wait_complete":
            self._trace_blocked(request, state)
            return False
        if self.cache.pp_size > 1:
            # Only stage 0's decision ends the wait, on every stage in the same
            # round (pp_prefetch_round); its clock times it (best_effort: 0 s).
            if state.wait_started is None:
                state.wait_started = time.perf_counter()
            self._trace_blocked(request, state)
            return False
        if policy == "timeout":
            now = time.perf_counter()
            expired = torch.tensor(
                state.wait_started is not None
                and now - state.wait_started > state.timeout_s,
                dtype=torch.int,
            )
            self.cache._all_reduce_attn_groups(expired, torch.distributed.ReduceOp.MAX)
            if not expired.item():
                if state.wait_started is None:
                    state.wait_started = now
                self._trace_blocked(request, state)
                return False
        # Consume any fully completed read before stopping. Running reads keep
        # their private slots until every rank has stopped writing to them.
        self.check_prefetch_events()
        if envs.SGLANG_PREFETCH_NO_CUT.get() and self.prefetches.get(request) is state:
            # This read is still running on some rank: wait for it to land or fail.
            self._trace_blocked(request, state)
            return False
        self._cancel_prefetch(request, policy)
        return True

    def _cancel_prefetch(self, request: CacheRequestHandle, reason: str) -> None:
        state = self.prefetches.get(request)
        if state is None:
            return
        if self.cache.pp_size > 1 and reason != "reset":
            # PP: a vote to stage 0, which alone decides (pp_prefetch_round).
            if state.cancel is None and not state.discard:
                state.cancel = reason
                # Leader admit: stage 0 ends the same prefetch in the same
                # iteration (the stages run the same calls); no vote.
                if self.cache.pp_rank > 0 and not self.pp_leader_admit:
                    self.pp_outbox.append(
                        (state.seq, state.ident, PP_VOTE_CANCEL, 0, 0)
                    )
        else:
            if not state.discard:
                self._trace_end(request, state, "discarded", reason)
            state.discard = True
        if state.future is not None:
            state.future.cancel()

    @staticmethod
    def _read_state(state: _ExternalCachePrefetch) -> str:
        future = state.future
        if state.miss:
            return "miss"
        if future is None:
            return "declined"
        if not future.done():
            return "read_running"  # declined too: the read still writes its slots
        if state.declined:
            return "declined"
        if future.cancelled() or future.exception() is not None:
            return "refused"
        return "landed" if future.result() is True else "refused"

    def _trace(self, event: str, request: CacheRequestHandle, prefetch, **fields):
        fields = dict(
            rid=request.rid, attempt=request.attempt_id, seq=prefetch.seq, **fields
        )
        logger.info("%s %s", event, json.dumps(dict(fields, t=round(time.time(), 3))))

    def _trace_blocked(self, request: CacheRequestHandle, state) -> None:
        if self.trace_prefetch and state.blocked_t is None:
            state.blocked_t = time.time()
            self._trace(
                "LINKER_PREFETCH_BLOCKED", request, state, state=self._read_state(state)
            )

    def _trace_end(
        self, request: CacheRequestHandle, state, outcome: str, reason: str
    ) -> None:
        if not self.trace_prefetch:
            return
        if reason in ("timeout", "best_effort") and self._read_state(state) == "landed":
            # The gate gave up on a read that had already landed here.
            self.prefetch_discard_after_landed += 1
            self._trace(
                "LINKER_PREFETCH_DISCARD_AFTER_LANDED",
                request,
                state,
                reason=reason,
                prefetch_discard_after_landed=self.prefetch_discard_after_landed,
            )
        self._trace(
            "LINKER_PREFETCH_END",
            request,
            state,
            outcome=outcome,
            reason=reason,
            blocked_t=state.blocked_t and round(state.blocked_t, 3),
            read_done_t=state.read_done_t and round(state.read_done_t, 3),
            prefetch_late_votes=self.prefetch_late_votes,
        )

    def prefetch_size(self, pool: PoolName) -> int:
        """Device slots still owned by prefetch, including discarded writes; a
        quarantined read's are held instead (pp_held_kv_slots)."""
        replaced = (state for _, state in self.pp_replaced.values())
        handed = (
            state for _, state, _ in self.pp_provisional.values() if not state.taken
        )
        return sum(
            len(transfer.device_indices)
            for state in (*self.prefetches.values(), *replaced, *handed)
            if not state.quarantined
            for _, transfer in state.component_transfers
            if transfer.name == pool and transfer.device_indices is not None
        )

    def check_prefetch_events(self) -> None:
        # Under PP stage 0 decides for every stage: pp_prefetch_round.
        if not self.prefetches or self.cache.pp_size > 1:
            return
        pending = list(self.prefetches)
        for request, (done, landed) in zip(pending, self._rank_progress(pending)):
            if done:
                self._finish_prefetch(request, publish=bool(landed))

    def _rank_progress(self, requests: list[CacheRequestHandle]) -> list[list[int]]:
        """[done, landed] per prefetch, MIN over the attention group."""
        progress = []
        for request in requests:
            state = self.prefetches[request]
            future = state.future
            done = future is None or future.done()
            landed = False
            try:
                if done and future is not None and not future.cancelled():
                    landed = future.result() is True
            except Exception:
                logger.warning("External linker prefetch failed", exc_info=True)
            progress.append([done, landed and not state.discard])
        # Keep the same operation order on every rank, including discarded
        # reads. Local cancellation must not change collective participation.
        verdicts = torch.tensor(progress, dtype=torch.int)
        self.cache._all_reduce_attn_groups(verdicts, torch.distributed.ReduceOp.MIN)
        return verdicts.tolist()

    def pp_prefetch_round(self, upstream, shutting_down: bool):
        """PP prefill, every stage at the transfer consensus of the same round,
        before that round's admission: stage 0 alone decides each prefetch, at
        most once, and every stage applies its decisions here, in its order
        (the forward chain is FIFO), so the gate answers alike everywhere.

        Stage 0 (``upstream`` None) decides from its own reads and clock and the
        votes of stages k >= 1 (``pp_take_ring_votes``). It discards as soon as
        any stage ends the prefetch (stage 0's miss, decline or timeout; a
        release or a newer try on any stage; a read that did not land; stores
        that hold different lengths), and publishes once every rank's read
        landed the same prefix; a discard wins within a round. A decided
        prefetch never changes: votes on it that come later are only counted
        (``prefetch_late_votes``). Its slots go back on every stage in the same
        round, once every rank's read has stopped. A prefetch still out
        ``PP_STALL_S`` after it was posted fail-stops ("PP prefetch stalled").

        The round is ``(number, decided, freed, votes)``: decided maps seq to
        (rid, ident, publish, reason), freed lists seqs, and votes collects the
        (stage, vote) pairs stages k >= 1 add on the way to the last stage,
        whose consensus the release ring brings back to stage 0.

        ``shutting_down`` is the scheduler's ``gracefully_exit``: no stall
        fail-stops while it is set, here or in the supervisor thread (which
        also reads the live flag, through ``pp_scheduler``).
        """
        self.pp_shutting_down = shutting_down
        if self.pp_leader_admit:
            self._pp_lead_round_start()
        if upstream is None:
            self.pp_round += 1
            decide = self._pp0_lead if self.pp_leader_admit else self._pp0_decide
            upstream = (self.pp_round, *decide(), [])
        number, decided, freed, votes = upstream
        states = self._pp_states()
        if self.pp_leader_admit and self.cache.pp_rank > 0:
            self._pp_fence(states, decided)
        for seq, (rid, ident, publish, reason, *_) in decided.items():
            if seq in states:
                self.pp_leader_admits += publish and self.pp_leader_admit
                self._pp_apply(seq, *states[seq], rid, ident, publish, reason, number)
            elif seq in self.pp_provisional:
                self._pp_settle(seq, rid, ident, publish)
        for seq in freed:
            if seq in states:
                self._pp_finish(seq, *states[seq], publish=False)
        if self.cache.pp_rank > 0:
            votes = votes + [(self.cache.pp_rank, v) for v in self._pp_own_votes()]
        self._pp_check_stalled(shutting_down)
        return number, decided, freed, votes

    def pp_carry_votes(self, consensus: PPPrefetchConsensus, released: bool):
        """PP last stage, at its release step: the loop does not release its
        first pp_async_batch_depth rounds (tmbs not yet full). Their votes are
        held and go with the next round it releases, so each vote enters the
        release ring exactly once."""
        number, decided, freed, votes = consensus.prefetch
        if not released:
            self.pp_held_votes += votes
            return consensus
        if not self.pp_held_votes:
            return consensus
        votes, self.pp_held_votes = self.pp_held_votes + votes, []
        return PPPrefetchConsensus(consensus, (number, decided, freed, votes))

    def pp_take_ring_votes(self, prefetch_round) -> None:
        """PP stage 0, at the release consensus: the votes stages k >= 1 added
        to a round on its way to the last stage; its next round decides."""
        self.pp_inbox.extend(prefetch_round[3])
        self.pp_ring_round = max(self.pp_ring_round, prefetch_round[0])

    def _pp_states(
        self,
    ) -> dict[int, tuple[CacheRequestHandle, _ExternalCachePrefetch]]:
        states = {
            state.seq: (request, state) for request, state in self.prefetches.items()
        }
        states.update(self.pp_replaced)
        return states

    def _pp0_decide(self):
        states = self._pp_states()
        self._pp_take_inbox(states)
        if not states:
            return {}, []
        now = time.perf_counter()
        policy = self.cache.prefetch_stop_policy
        no_cut = envs.SGLANG_PREFETCH_NO_CUT.get()
        order = sorted(states)
        rows, reasons, ends = [], [], []
        for seq in order:
            request, state = states[seq]
            votes = self.pp_stage_votes.get(seq, {}).values()
            stopped = [vote for vote in votes if vote[1]]
            own = self._read_state(state)
            ends.append({len(state.key), *(vote[3] for vote in stopped)})
            waited = state.wait_started is not None and (
                policy == "best_effort"
                or (policy == "timeout" and now - state.wait_started > state.timeout_s)
            )
            reason = (
                ("miss" if state.miss else "declined")
                if state.declined
                else state.cancel
                or ("stage_cancel" if any(vote[0] for vote in votes) else None)
                or ("stages_differ" if len(ends[-1]) > 1 else None)
                or (
                    "refused"
                    if own == "refused" or not all(vote[2] for vote in stopped)
                    else None
                )
                # SGLANG_PREFETCH_NO_CUT: no reason from the clock. The read waits
                # while any stage's runs, then publishes or ends as refused.
                or (policy if waited and not no_cut else None)
            )
            all_stopped = (
                own != "read_running" and len(stopped) == self.cache.pp_size - 1
            )
            rows.append([reason is None, all_stopped and own == "landed", all_stopped])
            reasons.append(reason)
        agreed = torch.tensor(rows, dtype=torch.int)
        self.cache._all_reduce_attn_groups(agreed, torch.distributed.ReduceOp.MIN)
        decided, freed = {}, []
        for seq, reason, seq_ends, (keep, landed, stopped) in zip(
            order, reasons, ends, agreed.tolist()
        ):
            request, state = states[seq]
            if not state.discard:
                if keep and not landed:
                    continue
                decided[seq] = (
                    request.rid,
                    state.ident,
                    bool(keep),
                    "landed" if keep else reason or "refused",
                )
            if stopped:
                self.pp_stage_votes.pop(seq, None)
                if len(seq_ends) > 1 and self.trace_prefetch:
                    # The stages' stores held different lengths: dropped everywhere.
                    self.prefetch_pp_stages_differ += 1
                    self._trace(
                        "LINKER_PREFETCH_PP_STAGES_DIFFER",
                        request,
                        state,
                        prefetch_pp_stages_differ=self.prefetch_pp_stages_differ,
                    )
                if not keep:
                    freed.append(seq)
        return decided, freed

    def _pp0_lead(self):
        """Stage 0 under leader admit: decides each prefetch from its own read
        and clock alone. It publishes once its read landed on every rank of its
        attention group (E0) and the store's pin answer went out in an earlier
        round's relay (V + 1), so every stage posted its read before this
        round's decision reaches it; the decision carries this stage's prefix
        end, which each stage checks at its fence. It discards for its own
        reasons, as _pp0_decide does. Stages k >= 1 vote only on a discard,
        once their read stopped: the slots go back once every stage's read
        stopped. It confirms an admission of round D once the release ring
        brought back a round >= D, first in the round (E)."""
        states = self._pp_states()
        self._pp_take_inbox(states)
        decided = {
            seq: (
                request.rid,
                state.ident,
                not state.fence_failed,
                "retract" if state.fence_failed else "confirmed",
                len(state.key),
            )
            for seq, (request, state, admitted) in sorted(self.pp_provisional.items())
            if admitted <= self.pp_ring_round and not state.retracted
        }
        if not states:
            return decided, []
        now = time.perf_counter()
        policy = self.cache.prefetch_stop_policy
        no_cut = envs.SGLANG_PREFETCH_NO_CUT.get()
        order = sorted(states)
        rows, reasons = [], []
        for seq in order:
            request, state = states[seq]
            votes = self.pp_stage_votes.get(seq, {}).values()
            own = self._read_state(state)
            waited = state.wait_started is not None and (
                policy == "best_effort"
                or (policy == "timeout" and now - state.wait_started > state.timeout_s)
            )
            reason = (
                ("miss" if state.miss else "declined")
                if state.declined
                else state.cancel
                or ("refused" if own == "refused" else None)
                # SGLANG_PREFETCH_NO_CUT, as in _pp0_decide: no reason from the clock.
                or (policy if waited and not no_cut else None)
            )
            landed = own == "landed" and state.future.pp_answer_relayed()
            all_stopped = (
                own != "read_running"
                and sum(vote[1] for vote in votes) == self.cache.pp_size - 1
            )
            rows.append([reason is None and not state.discard, landed, all_stopped])
            reasons.append(reason)
        agreed = torch.tensor(rows, dtype=torch.int)
        self.cache._all_reduce_attn_groups(agreed, torch.distributed.ReduceOp.MIN)
        freed = []
        for seq, reason, (keep, landed, stopped) in zip(
            order, reasons, agreed.tolist()
        ):
            request, state = states[seq]
            if not state.discard:
                if keep and not landed:
                    continue
                decided[seq] = (
                    request.rid,
                    state.ident,
                    bool(keep),
                    "landed" if keep else reason or "refused",
                    len(state.key),
                )
            elif stopped:
                self.pp_stage_votes.pop(seq, None)
                freed.append(seq)
        return decided, freed

    def _pp_lead_round_start(self) -> None:
        if set(self.cache.components) != {ComponentType.FULL}:
            # The hand-off of a read's pages to its request moves KV only.
            raise RuntimeError(
                "pp_leader_admit supports a KV-only cache (no SWA, mamba)"
            )
        now = time.perf_counter()
        if self.pp_round_t is not None:
            self.pp_round_s = min(now - self.pp_round_t, self.PP_ADMIT_FENCE_MAX_S)
        self.pp_round_t = now

    def _pp_fence(self, states, decided) -> None:
        """Stage k >= 1 under leader admit, before it applies the round's
        decisions: each read stage 0 publishes must have landed here, the
        prefix stage 0 read, on every rank of the attention group. A read still
        running is waited for until this stage's last round period from now;
        then it counts as not landed, and so does a read that ended otherwise.
        With pp_admit_failstop that stops this stage."""
        publish = [
            (seq, states[seq][1], end)
            for seq, (_, _, keep, _, end) in decided.items()
            if keep and seq in states
        ]
        if not publish:
            return
        start = time.perf_counter()
        deadline = start + self.pp_round_s
        waits = 0
        for _, state, _ in publish:
            if state.future is not None and not state.future.done():
                waits += 1
                while not state.future.done() and time.perf_counter() < deadline:
                    time.sleep(self.PP_ADMIT_FENCE_POLL_S)
        if waits:
            self.pp_admit_fence_waits += waits
            self.pp_admit_fence_us += int((time.perf_counter() - start) * 1e6)
        landed = torch.tensor(
            [
                [self._read_state(state) == "landed" and len(state.key) == end]
                for _, state, end in publish
            ],
            dtype=torch.int,
        )
        self.cache._all_reduce_attn_groups(landed, torch.distributed.ReduceOp.MIN)
        for (seq, state, end), (ok,) in zip(publish, landed.tolist()):
            if ok:
                continue
            what = (
                f"prefetch {seq} of {states[seq][0].rid} has not landed on stage "
                f"{self.cache.pp_rank} (read {self._read_state(state)}, prefix end "
                f"{len(state.key)} here, {end} on stage 0) in the round stage 0 "
                "admits it"
            )
            if self.pp_admit_failstop:
                self.pp_admit_failstops += 1
                raise RuntimeError(f"PP admit fence: {what} (pp_admit_failstop)")
            # The notice rides this round's votes; stage 0 retracts in E.
            self.pp_admit_fence_fails += 1
            self.pp_outbox.append((seq, state.ident, PP_VOTE_FAILED, 0, 0))
            logger.warning("PP admit fence: %s; stage 0 retracts it", what)

    def _pp_take_inbox(self, states) -> None:
        """Stage 0: records the votes received since its last round."""
        for stage, (seq, ident, kind, landed, end) in self.pp_inbox:
            if kind == PP_VOTE_FAILED:
                # A fence notice is never a stopped vote: a read released
                # before E stays held until its own stopped vote.
                if seq in self.pp_provisional:
                    request, state, _ = self.pp_provisional[seq]
                    self._pp_same_ident(seq, request, state, request.rid, ident)
                    state.fence_failed = True
                else:
                    self.prefetch_late_votes += 1
                continue
            if seq not in states:
                self.prefetch_late_votes += 1  # freed, or dropped by a reset
                continue
            request, state = states[seq]
            if ident != state.ident:
                raise RuntimeError(
                    f"PP stages diverged: prefetch {seq} is {request.rid} (attempt, "
                    f"try, key digest {state.ident[1:]}) on stage 0, {ident[1:]} "
                    f"on stage {stage}"
                )
            if state.discard:
                self.prefetch_late_votes += 1
            vote = self.pp_stage_votes.setdefault(seq, {}).setdefault(
                stage, [0, 0, 0, 0]
            )
            if kind == PP_VOTE_CANCEL:
                vote[0] = 1
            else:
                vote[1:] = 1, landed, end
        self.pp_inbox.clear()

    def _pp_apply(
        self, seq, request, state, rid, ident, publish, reason, number=0
    ) -> None:
        self._pp_same_ident(seq, request, state, rid, ident)
        if publish:
            if self.pp_leader_admit:
                self._pp_handoff(seq, request, state, number)
            else:
                self._pp_finish(seq, request, state, publish=True)
            return
        self._trace_end(request, state, "discarded", reason)
        state.discard = True
        # Leader admit: any discard, also one before admission, retires the read
        # as a retract does: held, out of the stall check, until every stage's
        # read is quiet (design section 6, point 2).
        state.quarantined = self.pp_leader_admit
        if state.future is not None:
            state.future.cancel()

    def _pp_finish(self, seq, request, state, *, publish: bool) -> None:
        if self.prefetches.get(request) is state:
            del self.prefetches[request]
        else:
            del self.pp_replaced[seq]
        self._finish_state(request, state, publish=publish)

    def _pp_same_ident(self, seq, request, state, rid, ident) -> None:
        if ident != state.ident:
            raise RuntimeError(
                f"PP stages diverged: prefetch {seq} is {request.rid} (attempt, try, "
                f"key digest {state.ident[1:]}) on stage {self.cache.pp_rank}, "
                f"{rid} {ident[1:]} on stage 0"
            )

    def _pp_handoff(self, seq, request, state, number) -> None:
        """Leader admit, every stage in the admit round D: the read's pages go to
        its request as a private tail (match reports them, allocation writes
        them into the row, pp_take_handoff), outside the tree until stage 0
        confirms the admission in round E. Stage 0 publishes only a read that
        no stage cancelled, so the state is the request's current one."""
        del self.prefetches[request]
        self._trace_end(request, state, "published", "landed")
        full = {t.name: t for _, t in state.component_transfers}[PoolName.KV]
        end = len(state.key)
        self.private_load_indices[request.rid] = full.device_indices
        self.pp_provisional[seq] = (request, state, number)
        self.pp_handoffs[request] = seq
        self.cache.prefetch_loaded_tokens_by_reqid[request] = len(full.device_indices)
        self.cache.prefetch_loaded_storage_start_by_reqid[request] = end - len(
            full.device_indices
        )

    def _pp_settle(self, seq, rid, ident, confirmed: bool) -> None:
        """Leader admit, every stage in round E: stage 0's confirm of an
        admission of round D. A request that took the pages keeps them, and its
        next checkpoint inserts them; otherwise they enter the tree now, as a
        publish does without leader admit."""
        request, state, _ = self.pp_provisional[seq]
        self._pp_same_ident(seq, request, state, rid, ident)
        if not confirmed:
            self._pp_retract(seq, request, state)
            return
        del self.pp_provisional[seq]
        self.pp_taken_reqs.pop(seq, None)
        self._pp_drop_handoff(request, send=True)
        self.pp_admit_confirms += 1
        if state.taken:
            self.cache.dec_lock_ref(state.anchor_node_id, state.anchor_lock)
        else:
            self._finish_state(request, state, publish=True, trace=False)

    def _pp_retract(self, seq, request, state) -> None:
        """Leader admit, every stage in round E: stage 0 retracts an admission
        some stage's fence failed. Nothing of the request left P (pp_holds).
        Not taken: its read is discarded now, and the request, still waiting,
        matches without it. Taken: the request stays held until no step of it
        is in flight; the scheduler then requeues it (pp_take_retracts) and its
        row release discards the read. A discarded read's pages are freed only
        once every stage's read is quiet, with no time bound."""
        self.pp_admit_retracts += 1
        if self.trace_prefetch:
            self._trace("LINKER_PREFETCH_RETRACT", request, state)
        self.pp_deferred_sends.pop(request, None)
        if state.taken:
            state.retracted = True
            self.pp_retracts.append(self.pp_taken_reqs.pop(seq))
        else:
            self.pp_row_released(request, row=False)

    def pp_take_retracts(self) -> list[Req]:
        reqs, self.pp_retracts = self.pp_retracts, []
        return reqs

    def pp_retracting(self, req: Req) -> bool:
        """A retracted request whose steps still run: their results are dropped."""
        seq = self.pp_handoffs.get(req.cache_request_handle)
        return seq is not None and self.pp_provisional[seq][1].retracted

    def _pp_drop_handoff(self, request, *, send: bool) -> None:
        del self.pp_handoffs[request]
        self.private_load_indices.pop(request.rid, None)
        req = self.pp_deferred_sends.pop(request, None)
        if send and req is not None:
            self.pp_confirmed_sends.append(req)

    def _pp_handoff_match(self, key, req, result: MatchResult) -> MatchResult:
        """Leader admit: a provisional read's request matches the read's pages
        past the tree's prefix (the anchor) as a tail it owns from allocation
        on; the anchor stays the tree's."""
        seq = self.pp_handoffs.get(req.cache_request_handle)
        if seq is None:
            return result
        _, state, _ = self.pp_provisional[seq]
        tail = self.private_load_indices.get(req.rid)
        end = len(state.key)
        if (
            tail is None
            or len(key) < end
            or result.device_prefix_len != end - len(tail)
        ):
            return result
        return result._replace(
            device_prefix_len=end, cache_protected_len=end - len(tail)
        )

    def pp_take_handoff(self, req: Req) -> None:
        """Allocation wrote a provisional read's pages into the request's row:
        the request frees them from now on (pp_release_row protects them)."""
        seq = self.pp_handoffs.get(req.cache_request_handle)
        if seq is not None:
            self.pp_provisional[seq][1].taken = True
            self.pp_taken_reqs[seq] = req
            self.private_load_indices.pop(req.rid, None)

    def pp_holds(self, req: Req) -> bool:
        """Leader admit: the request is provisional; it inserts nothing into
        the tree and sends no KV (pp_defer_send) before round E."""
        return req.cache_request_handle in self.pp_handoffs

    def pp_defer_send(self, req: Req, last_chunk: bool) -> bool:
        """A provisional request's KV send waits for E: a skipped range is
        covered by its next send (start_send_idx does not move), and a skipped
        last send goes out once in E (pp_take_confirmed_sends)."""
        if req.cache_request_handle not in self.pp_handoffs:
            return False
        if last_chunk:
            self.pp_deferred_sends[req.cache_request_handle] = req
        self.pp_admit_deferred_sends += 1
        return True

    def pp_take_confirmed_sends(self) -> list[Req]:
        sends, self.pp_confirmed_sends = self.pp_confirmed_sends, []
        return sends

    def pp_release_row(self, req: Req) -> None:
        """A provisional request gives its row back before E (an abort, a
        requeue): it frees only past the read's pages, and inserts nothing
        (pp_holds until on_release); the pages go back to their state there."""
        seq = self.pp_handoffs.get(req.cache_request_handle)
        if seq is not None and self.pp_provisional[seq][1].taken:
            req.kv.protect_prefix(len(self.pp_provisional[seq][1].key))

    def pp_row_released(self, request: CacheRequestHandle, *, row: bool) -> None:
        """A provisional request is released before E, without a row (release)
        or once its row is freed (on_release): its read is discarded on every
        stage (the same call in the same iteration), and its pages are freed
        once every stage's read stopped, as any discard."""
        seq = self.pp_handoffs.get(request)
        if seq is None or self.pp_provisional[seq][1].taken != row:
            return
        _, state, _ = self.pp_provisional.pop(seq)
        self.pp_taken_reqs.pop(seq, None)
        state.taken = state.retracted = False
        state.quarantined = True
        self._pp_drop_handoff(request, send=False)
        state.discard = True
        self.pp_replaced[seq] = (request, state)

    def _pp_own_votes(self) -> list[tuple]:
        """Stage k >= 1: its cancels, then a stopped vote per read that stopped
        on every rank of the attention group (only one of them sends)."""
        votes, self.pp_outbox = self.pp_outbox, []
        states = self._pp_states()
        pending = [states[seq][1] for seq in sorted(states)]
        if self.pp_leader_admit:
            # Leader admit: every read is still polled each round (the store
            # posts there), but only a discarded one votes.
            pending = [
                state for state in pending if self._read_state(state) and state.discard
            ]
        pending = [state for state in pending if not state.voted_stop]
        if not pending:
            return votes
        reads = [self._read_state(state) for state in pending]
        progress = torch.tensor(
            [[read != "read_running", read == "landed"] for read in reads],
            dtype=torch.int,
        )
        # Every rank holds the same pending list: voted_stop follows the MIN.
        self.cache._all_reduce_attn_groups(progress, torch.distributed.ReduceOp.MIN)
        for state, (stopped, landed) in zip(pending, progress.tolist()):
            if stopped:
                state.voted_stop = True
                votes.append(
                    (state.seq, state.ident, PP_VOTE_STOPPED, landed, len(state.key))
                )
        return votes

    def _pp_check_stalled(self, shutting_down: bool) -> None:
        states = self._pp_states()
        if self.pp_leader_admit:
            self._pp_warn_quarantined(states)
            states = {
                seq: entry for seq, entry in states.items() if not entry[1].quarantined
            }
        oldest = None
        if states:
            seq = min(states)  # seqs grow in creation order
            oldest = (states[seq][1].created_t, seq, states[seq][0].rid)
        self.pp_oldest = oldest
        if not states or shutting_down:
            return
        now = time.perf_counter()
        for seq, (request, state) in states.items():
            waited = now - state.created_t
            if waited > self.PP_STALL_S:
                missing = [
                    stage
                    for stage in range(self.cache.pp_size)
                    if (stage == 0 and self._read_state(state) == "read_running")
                    or (
                        stage
                        and not self.pp_stage_votes.get(seq, {}).get(stage, [0, 0])[1]
                    )
                ]
                raise RuntimeError(
                    f"PP prefetch stalled: prefetch {seq} of {request.rid} still "
                    f"holds its slots {waited:.0f} s after stage "
                    f"{self.cache.pp_rank} posted it ("
                    + (
                        f"no stopped vote from stages {missing}"
                        if self.cache.pp_rank == 0
                        else "no decision from stage 0"
                        if not state.discard
                        else "a read still running"
                    )
                    + ")"
                )

    def _pp_warn_quarantined(self, states) -> None:
        now = time.perf_counter()
        for seq, (request, state) in states.items():
            if (
                state.quarantined
                and not state.quarantine_warned
                and now - state.created_t > state.timeout_s
            ):
                state.quarantine_warned = True
                logger.warning(
                    "PP admit: prefetch %d of %s is past its deadline and its read is "
                    "not quiet on every stage yet (read %s here); its %d KV slots "
                    "stay held until it is, with no time bound",
                    seq,
                    request.rid,
                    self._read_state(state),
                    self._pp_kv_slots(state),
                )

    @staticmethod
    def _pp_kv_slots(state) -> int:
        return sum(
            len(t.device_indices)
            for _, t in state.component_transfers
            if t.name == PoolName.KV and t.device_indices is not None
        )

    def pp_held_kv_slots(self) -> int:
        """KV slots of discarded reads held until every stage's read is quiet:
        the idle leak check's [held] term (leader admit is KV-only)."""
        return sum(
            self._pp_kv_slots(state)
            for _, state in self._pp_states().values()
            if state.quarantined
        )

    def pp_quarantined_pages(self) -> int:
        """KV pages of discarded reads held past their deadline."""
        slots = sum(
            self._pp_kv_slots(state)
            for _, state in self._pp_states().values()
            if state.quarantine_warned
        )
        return slots // self.cache.page_size

    def _pp_supervise(self) -> None:
        """PP prefill, a daemon thread: fail-stops this rank once a prefetch
        has held its slots PP_STALL_S, also when the scheduler thread never
        gets to _pp_check_stalled (blocked receiving from a silent stage, where
        the native watchdog, which watches only a running batch, is off). It
        reads pp_oldest and pp_shutting_down, which the scheduler thread sets,
        and the scheduler's own gracefully_exit (pp_scheduler), so a shutdown
        counts from the moment it is set, whatever the scheduler thread blocks
        in next. It takes no lock on the scheduler's path. The exit is the native
        watchdog's, with a bounded dump: SIGQUIT to the parent, which takes the
        server down, PP_STALL_EXIT_DELAY_S after the stall line whether or not
        the py-spy dump returned."""
        interval = min(10.0, self.PP_STALL_S / 10)
        while True:
            if self.pp_supervisor_stop.wait(interval):
                return  # closed
            oldest, scheduler = self.pp_oldest, self.pp_scheduler
            exiting = self.pp_shutting_down or (
                scheduler is not None and scheduler.gracefully_exit
            )
            if oldest is not None and not exiting:
                created_t, seq, rid = oldest
                waited = time.perf_counter() - created_t
                if waited > self.PP_STALL_S:
                    break
        logger.error(
            "PP prefetch stalled: prefetch %d of %s still holds its slots %.0f s "
            "after stage %d posted it (no round checked it: the scheduler thread "
            "is blocked)",
            seq,
            rid,
            waited,
            self.cache.pp_rank,
        )
        # py-spy runs subprocess.run without a timeout: on its own thread, so a
        # dump that never returns cannot hold back the signal.
        threading.Thread(
            target=pyspy_dump_schedulers, name="pp-prefetch-stall-dump", daemon=True
        ).start()
        time.sleep(self.PP_STALL_EXIT_DELAY_S)
        self.pp_parent.send_signal(signal.SIGQUIT)

    def _finish_prefetch(
        self, request: CacheRequestHandle, *, publish: bool, reason: str = "refused"
    ) -> None:
        state = self.prefetches.pop(request, None)
        if state is not None:
            self._finish_state(request, state, publish=publish, reason=reason)

    def _finish_state(
        self, request, state, *, publish: bool, reason: str = "refused", trace=True
    ) -> None:
        publish = publish and not state.discard  # a discarded read never publishes
        if not state.discard and trace:
            # refused: some rank or stage did not land its read (False, failed
            # or declined); stages_differ: their stores held different lengths.
            outcome = ("published", "landed") if publish else ("discarded", reason)
            self._trace_end(request, state, *outcome)
        # Event polling or reset/close has already quiesced every device writer.
        if state.future is not None:
            assert state.future.done()
        end = len(state.key)
        try:
            if not publish:
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT, None, state.component_transfers, end
                )
                return
            by_pool = {t.name: t for _, t in state.component_transfers}
            storage = self.cache.kv_storage()
            full = by_pool[PoolName.KV].device_indices
            start = end - len(full)
            evicted = {}
            if ComponentType.SWA in self.cache.components:
                swa = by_pool.get(PoolName.SWA)
                if swa is not None:
                    storage.bind_window(
                        storage.tree_sub_pool(ComponentType.SWA.name),
                        full[-len(swa.device_indices) :],
                        swa.device_indices,
                    )
                page = self.cache.page_size
                window = (self.cache.sliding_window_size + page - 1) // page * page
                evicted[ComponentType.SWA] = (
                    end if self._skip_swa else max(0, end - window)
                )
            prefix = self.cache.path_device_indices(state.anchor_node_id)
            assert len(prefix) == start
            # The normal insert protects the borrowed prefix and frees duplicate
            # fetched slots. Avoid writing the just-fetched data back to storage.
            mamba = by_pool.get(PoolName.MAMBA)
            if mamba is not None:
                sub_pool = storage.tree_sub_pool(ComponentType.MAMBA.name)
                # A restored checkpoint has no pending ReplaySSM updates.
                storage.restart_replay(sub_pool, mamba.device_indices)
            inserted = self.cache.insert(
                InsertParams(
                    key=state.key,
                    value=torch.cat([prefix, full]),
                    mamba_value=mamba.device_indices if mamba is not None else None,
                    prev_prefix_len=start,
                    inserted_len=end,
                    component_evicted_seqlens=evicted,
                )
            )
            if mamba is not None and inserted.mamba_exist:
                storage.free_state_slots(sub_pool, mamba.device_indices)
            if state.cancel is None:
                # A released or superseded request only leaves its KV to the tree.
                self.cache.prefetch_loaded_tokens_by_reqid[request] = len(full)
                self.cache.prefetch_loaded_storage_start_by_reqid[request] = start
        finally:
            self.cache.dec_lock_ref(state.anchor_node_id, state.anchor_lock)

    def _sync_restorable_prefix(
        self, restorable: list[int], *, num_pages: int, device_hit_pages: int
    ) -> int:
        """Intersect the per-rank sets of restorable prefix lengths and return the
        longest one, or 0 when the ranks share none beyond the device prefix.

        A rank's set is sparse, so reducing per-rank maxima could land on a
        length that only some ranks can restore. On a 0/1 mask MIN is AND, which
        makes the reduction an intersection.
        """
        mask = torch.zeros(num_pages + 1, dtype=torch.int)
        for pages in restorable:
            if device_hit_pages < pages <= num_pages:
                mask[pages] = 1
        self.cache._all_reduce_attn_groups(mask, torch.distributed.ReduceOp.MIN)
        common = mask.nonzero()
        if common.numel() == 0:
            return 0
        return int(common[-1].item())

    def _tail_hashes(
        self, key: RadixKey, result: MatchResult, device_hit_len: int
    ) -> list[str]:
        """Per-page storage hashes for the device-uncached tail of the prefix."""
        last_hash = None
        if device_hit_len > 0:
            last_hash = self.cache.get_last_hash_value(result.last_device_node)
            if last_hash is None:
                # Without the anchor the tail would hash as if it started at the
                # sequence head, yielding keys that can never match.
                return []
        page = self.cache.page_size
        tail_len = (len(key) - device_hit_len) // page * page
        if tail_len == 0:
            return []
        return get_storage_hash_str(
            key[device_hit_len : device_hit_len + tail_len],
            last_hash,
            page_size=page,
        )

    # ---- init_load_back: remote -> request-private device slots ----

    def load_back(self, req: Req) -> tuple[int, NodeId]:
        """Queue the external hit into device slots owned by ``req``.

        The loaded tail extends the request's prefix but stays out of the
        tree (``req.last_node`` is unchanged): the request inserts it like
        computed KV after its forward, once :meth:`finish_loads` has confirmed
        the load.
        """
        cache = self.cache
        hit = self.hit_markers.pop(req.rid, None)
        if hit is None:
            return 0, req.last_node

        device_hit_len = hit.device_hit_len
        tail_hashes = hit.tail_hashes
        prefix_len = device_hit_len + len(tail_hashes) * cache.page_size

        # Build per-component linker transfers.
        component_transfers: list[tuple[TreeComponent, PoolTransfer]] = []
        for component in self._components:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.LOAD, None, tail_hashes
            )
            if transfer is None:
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT,
                    req,
                    component_transfers,
                    prefix_len,
                )
                return 0, req.last_node
            component_transfers.append((component, transfer))

        full_transfer = component_transfers[0][1]
        assert full_transfer.name == PoolName.KV
        # Queue before PREPARE touches the request, so a refused load only has
        # the allocations to undo before falling back to recompute. The result
        # depends on the transfers alone, so every rank takes the same branch.
        try:
            queued = self.cache_linker.load(
                req.rid, [transfer for _, transfer in component_transfers]
            )
        except BaseException:
            self._update_load(
                ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len
            )
            raise
        if not queued:
            self._update_load(
                ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len
            )
            return 0, req.last_node
        self._update_load(
            ExternalLinkerLoadPhase.PREPARE,
            req,
            component_transfers,
            prefix_len,
        )

        # Components omitted from the linker do not run their PREPARE hook.
        # Keep a non-restorable SWA range as tombstones instead of rebuilding
        # it from an uninitialized FULL-to-SWA mapping when the tail is inserted.
        if self._skip_swa:
            req.kv.set_evicted_seqlen(
                ComponentType.SWA,
                max(req.kv.get_evicted_seqlen(ComponentType.SWA), prefix_len),
            )

        # match placed the SWA branch point before this tail was known; a point
        # the tail covers is gone, since the request inserts the whole tail.
        if (
            req.swa_branching_seqlen is not None
            and req.swa_branching_seqlen <= prefix_len
        ):
            req.swa_branching_seqlen = None
        self.private_load_indices[req.rid] = full_transfer.device_indices
        self.inflight_load_rids.append(req.rid)
        return len(full_transfer.device_indices), req.last_node

    def _update_load(
        self,
        phase: ExternalLinkerLoadPhase,
        req: Req | None,
        component_transfers: list[tuple[TreeComponent, PoolTransfer]],
        prefix_len: int,
    ) -> list[PoolTransfer]:
        if not component_transfers:
            return []
        full = component_transfers[0][1]
        result = []
        transfers = (
            reversed(component_transfers)
            if phase == ExternalLinkerLoadPhase.ABORT
            else component_transfers
        )
        for component, transfer in transfers:
            transfer = component.update_external_linker_load(
                phase, req, full, transfer, prefix_len
            )
            if transfer is not None:
                result.append(transfer)
        return result

    # ---- offload: device -> remote, driven by the write-through chain ----

    def offload_nodes(self, node_ids: Sequence[NodeId]) -> None:
        """Persist a write-through chain, skipping nodes already in the store."""
        for node_id in node_ids:
            transfers = self.cache.tree_core.build_external_linker_offload_transfers(
                node_id
            )
            if transfers is None:
                continue
            if self._skip_swa:
                transfers = [t for t in transfers if t.name != PoolName.SWA]
            if self.offload_skip_prefix_len:
                transfers = self._drop_offload_skip_prefix(node_id, transfers)
                if transfers is None:
                    continue
            self._offload_node(node_id, transfers)

    @contextmanager
    def skip_offload_prefix(self, length: int):
        """Skip offloading the first ``length`` radix-key units during an insert."""
        self.offload_skip_prefix_len = length
        try:
            yield
        finally:
            self.offload_skip_prefix_len = 0

    def _drop_offload_skip_prefix(
        self, node_id: NodeId, transfers: list[PoolTransfer]
    ) -> Optional[list[PoolTransfer]]:
        info = self.cache.tree_core.collect_path_info([node_id])[0][-1]
        page = self.cache.page_size
        kept = []
        for transfer in transfers:
            first = info.path_end - len(transfer.keys) * page
            drop = min(
                len(transfer.keys),
                max(0, (self.offload_skip_prefix_len - first) // page),
            )
            if drop == len(transfer.keys):
                if transfer.name == PoolName.KV:
                    # The caller delegates storage of this prefix to another writer.
                    # Mark it stored locally to suppress uploads, without a persistence ACK.
                    self.cache.tree_core.mark_external_cache_stored_path(
                        node_id, info.parent_id
                    )
                    return None
                continue
            if drop:
                transfer = replace(
                    transfer,
                    keys=transfer.keys[drop:],
                    device_indices=transfer.device_indices[drop * page :],
                )
            kept.append(transfer)
        return kept

    def _offload_node(self, node_id: NodeId, transfers: list[PoolTransfer]) -> None:
        cache = self.cache
        lock_params = cache.inc_lock_ref(node_id).to_dec_params()
        try:
            queued = self.cache_linker.offload(
                transfers, session_id=getattr(cache, "insert_session_id", None)
            )
        except BaseException:
            cache.dec_lock_ref(node_id, lock_params)
            raise
        if not queued:
            cache.dec_lock_ref(node_id, lock_params)
            return

        cache.tree_core.mark_external_linker_offload_pending(node_id)
        self.pending_offloads.append(_PendingOffload(node_id, lock_params, [node_id]))

    def replace_pending_offload_node(
        self, ack_id: NodeId, old_node_id: NodeId, new_node_ids: list[NodeId]
    ) -> None:
        for index, pending in enumerate(self.pending_offloads):
            if pending.lock_node_id != ack_id:
                continue
            publish_node_ids = []
            for node_id in pending.publish_node_ids:
                if node_id == old_node_id:
                    publish_node_ids.extend(new_node_ids)
                else:
                    publish_node_ids.append(node_id)
            self.pending_offloads[index] = pending._replace(
                publish_node_ids=publish_node_ids
            )
            return

    def num_completed_offloads(self) -> int:
        return min(
            self.cache_linker.num_completed_offloads(), len(self.pending_offloads)
        )

    def take_completed_offloads(self, finish_count: int) -> list[bool]:
        assert finish_count <= len(self.pending_offloads)
        return [self.cache_linker.pop_completed_offload() for _ in range(finish_count)]

    def commit_completed_offloads(self, successes: Sequence[bool]) -> None:
        assert len(successes) <= len(self.pending_offloads)
        for success in successes:
            pending = self.pending_offloads.pop(0)
            self.cache.tree_core.finish_external_linker_offload(
                pending.publish_node_ids, pending.lock_node_id, success
            )
            self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)

    def start_layer_wise_loading(self) -> int:
        self.inflight_load_index = self.cache_linker.start_layer_wise_loading()
        return self.inflight_load_index

    def finish_loads(self) -> list[str]:
        """Wait for the loads of the batch that just ran; return the rids whose
        KV did not land, identically on every rank.

        Runs after that batch's forward, so no slot it wrote to has been freed
        or inserted yet. Every rank holds the same ``inflight_load_rids``
        because ``match`` reduces the hit across ranks, so either all ranks or
        none enter the reduction. The verdict is reduced because an MLA dedup
        peer only receives the broadcast and never sees the source's error.
        """
        rids, self.inflight_load_rids = self.inflight_load_rids, []
        if not rids:
            return []
        index, self.inflight_load_index = self.inflight_load_index, -1
        landed = torch.tensor(
            [int(self.cache_linker.finish_layer_wise_loading(index))],
            dtype=torch.int,
        )
        self.cache._all_reduce_attn_groups(landed, torch.distributed.ReduceOp.MIN)
        for rid in rids:
            self.private_load_indices.pop(rid, None)
        if landed.item():
            return []
        logger.error(
            "External linker load failed; aborting %d request(s): %s", len(rids), rids
        )
        return rids

    # ---- lifecycle ----

    def reset(self) -> None:
        self.cache_linker.reset()
        self._clear_state()

    def _clear_state(self) -> None:
        for request in list(self.prefetches):
            self._cancel_prefetch(request, "reset")
            self._finish_prefetch(request, publish=False)
        for request, state in self.pp_replaced.values():
            if state.future is not None:
                state.future.cancel()
            self._finish_state(request, state, publish=False)
        self.pp_replaced.clear()
        for request, state, _ in self.pp_provisional.values():
            if state.taken:
                self.cache.dec_lock_ref(state.anchor_node_id, state.anchor_lock)
            else:
                self._finish_state(request, state, publish=False)
        self.pp_provisional.clear()
        self.pp_handoffs.clear()
        self.pp_deferred_sends.clear()
        self.pp_confirmed_sends.clear()
        self.pp_taken_reqs.clear()
        self.pp_retracts.clear()
        self.pp_stage_votes.clear()
        self.pp_inbox.clear()
        self.pp_outbox.clear()
        self.pp_held_votes.clear()
        self.pp_oldest = None
        self.hit_markers.clear()
        self.inflight_load_rids.clear()
        self.private_load_indices.clear()
        self.inflight_load_index = -1
        for pending in self.pending_offloads:
            self.cache.tree_core.finish_external_linker_offload(
                pending.publish_node_ids, pending.lock_node_id, False
            )
            self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)
        self.pending_offloads.clear()

    def release_request(self, request: CacheRequestHandle) -> None:
        rid = request.rid
        self.hit_markers.pop(rid, None)
        self._cancel_prefetch(request, "released")
        if self.pp_handoffs:
            self.pp_row_released(request, row=False)
        # A queued load targets slots the request owns and is about to free.
        # A started one is finished by finish_loads before anything is freed.
        if rid in self.inflight_load_rids and self.cache_linker.cancel_queued_load(rid):
            self.inflight_load_rids.remove(rid)
            self.private_load_indices.pop(rid, None)

    def close(self) -> None:
        self.pp_supervisor_stop.set()
        self.cache_linker.close()
        self._clear_state()
