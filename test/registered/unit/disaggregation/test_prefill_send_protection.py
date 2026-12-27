"""Keep chunked KV transfers alive across radix-cache checkpoints."""

import unittest
from array import array
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.common.conn import CommonKVSender
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
    launch_copy_counts,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
    window_sub_pool_of,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _RecordingAllocator(SWATokenToKVPoolAllocator):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.freed = set()

    def free_full(self, indices):
        self.freed.update(indices.tolist())
        return super().free_full(indices)

    def free_segment(self, indices, *, start_pos):
        self.freed.update(indices.tolist())
        return super().free_segment(indices, start_pos=start_pos)

    def free_full_segment(self, indices, *, start_pos):
        self.freed.update(indices.tolist())
        return super().free_full_segment(indices, start_pos=start_pos)


class _Sender:
    """Transfers remain in flight until the test explicitly retires them."""

    # No transfer engine: a page move waits for nothing of these sends.
    kv_mgr = None
    bootstrap_room = 0

    def __init__(self):
        self.in_flight = set()
        self.sends = []

    def get_max_transfer_tokens(self):
        return None

    def send(self, page_indices, state_indices=None, num_kv_tokens=None):
        pages = np.asarray(page_indices).reshape(-1).tolist()
        self.in_flight.update(pages)
        self.sends.append(pages)


class _HostSender:
    """A sender that takes host-tensor indices, as Mooncake's does; it records
    each send's pages, token count and state rows."""

    supports_host_tensor_indices = True
    kv_mgr = SimpleNamespace(kv_shard_size=1, enable_all_cp_ranks_for_transfer=False)
    bootstrap_room = 0

    def __init__(self):
        self.sends = []
        self.events = []

    def init(self, num_pages, metadata_buffer_index):
        pass

    def get_max_transfer_tokens(self):
        return None

    def send(self, page_indices, state_indices=None, num_kv_tokens=None, **kw):
        states = None
        if state_indices is not None:
            states = [np.asarray(s).reshape(-1).tolist() for s in state_indices]
        self.sends.append(
            (np.asarray(page_indices).reshape(-1).tolist(), num_kv_tokens, states)
        )
        self.events.append(kw.get("indices_event"))


class _Event:
    def record(self, stream=None):
        pass


def _scheduler(cache, allocator, pool):
    scheduler = SchedulerDisaggregationPrefillMixin()
    scheduler.tree_cache = cache
    scheduler.token_to_kv_pool_allocator = allocator
    scheduler.req_to_token_pool = pool
    scheduler.enable_staging = False
    scheduler.kv_checksum_computer = None
    scheduler.disagg_metadata_buffers = SimpleNamespace(set_buf=lambda req: None)
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
        kv_manager=SimpleNamespace(
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[])
        )
    )
    scheduler.disagg_prefill_pending_chunk_rids = set()
    return scheduler


def _drive(
    backend, chunk_ends, *, sibling, swa_size=128, unpublished=False, skip_insert=False
):
    pool = ReqToTokenPool(
        size=4, row_width=128, device="cpu", enable_memory_saver=False
    )
    kv = SWAKVPool(
        size=256,
        size_swa=swa_size,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=8,
        swa_attention_layer_ids=[0],
        full_attention_layer_ids=[1],
        device="cpu",
    )
    allocator = _RecordingAllocator(
        size=256,
        size_swa=swa_size,
        page_size=1,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=kv,
        need_sort=False,
        req_to_token_pool=pool,
    )
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            sliding_window_size=4,
            tree_core_backend=backend,
            tree_slots=tree_slots_of((ComponentType.FULL, ComponentType.SWA), window=4),
        )
    )

    def insert(tokens):
        # The cache frees the duplicate prefix of the inserted value itself.
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", tokens)), value=allocator.alloc(len(tokens))
            )
        )

    prefix = list(range(1, 5))
    old_suffix = list(range(100, 116))
    insert(prefix)
    insert(prefix + old_suffix)
    base = cache.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", prefix)))
    ).last_device_node
    held = cache.lock(base)
    cache.evict(EvictParams(window_num_tokens={"swa": len(old_suffix)}))
    cache.unlock(held)

    tokens = prefix + old_suffix[:8] + list(range(200, 208))
    tokens += list(range(300, 300 + chunk_ends[-1] - len(tokens)))
    req = Req("branched", None, array("q", tokens), SamplingParams(max_new_tokens=1))
    pool.alloc([req])
    req.init_next_round_input(tree_cache=cache)
    assert req.swa_branching_seqlen == 12
    assert not req.pending_bootstrap
    pool.write(
        (req.kv.req_pool_idx, slice(0, len(prefix))),
        cache.path_device_indices(req.last_node),
    )
    req.extend_end = len(prefix)
    req.lock = cache.lock(req.last_node)
    req.disagg_kv_sender = sender = _Sender()
    req.pending_bootstrap = unpublished
    req.skip_radix_cache_insert = skip_insert
    scheduler = _scheduler(cache, allocator, pool)
    scheduler.chunked_req = req
    running = SimpleNamespace(batch_is_full=True)
    row = pool.req_to_token[req.kv.req_pool_idx]
    steps = []

    for i, end in enumerate(chunk_ends):
        if i == 1 and sibling:
            insert(tokens[:20])
        need = end - req.extend_end
        available = allocator.swa_available_size()
        assert available + cache.window_evictable_size("swa") >= need, (
            f"prefill stalled at {req.extend_end}, protected={req.kv.cache_protected_len}"
        )
        if available < need:
            cache.evict(EvictParams(window_num_tokens={"swa": need - available}))
        sent_before = req.start_send_idx
        row_before = row[:sent_before].clone()
        in_flight = set(sender.in_flight)
        allocator.freed.clear()
        pool.write(
            (req.kv.req_pool_idx, slice(req.extend_end, end)), allocator.alloc(need)
        )
        req.kv.set_row_len(end)
        req.extend_end = end
        if unpublished:
            scheduler.checkpoint_disagg_prefill(req)
        elif end < len(tokens):
            scheduler.process_prefill_chunk(last_batch=None, running_batch=running)
        else:
            scheduler.checkpoint_disagg_prefill(req)
            scheduler.send_kv(req)
        steps.append(
            SimpleNamespace(
                freed=set(allocator.freed),
                freed_in_flight=allocator.freed & in_flight,
                remapped=not torch.equal(row[:sent_before], row_before),
                protected=req.kv.cache_protected_len,
                sent=req.start_send_idx,
                swa_evicted=req.kv.get_evicted_seqlen("swa"),
                branch_hit=(
                    cache.match_prefix(
                        MatchPrefixParams(key=RadixKey(array("q", tokens[:12])))
                    ).device_prefix_len
                    if unpublished
                    else None
                ),
            )
        )

    sender.in_flight.clear()
    release_kv_cache(req, cache, checkpoint=False)
    cache.sanity_check()
    return steps


def _last_send(backend, *, on, sibling=0, bootstrapped=False, moved=False):
    """The PP rig's last send of a request with a cached prefix [0, 4), chunks
    [4, 12) and [12, 20), parked (or ``bootstrapped`` at prefix 0) under
    prefill_complete, staging on an 8-token grid: chunk 1 is checkpointed,
    chunk 2 launched, then ``sibling`` tokens of the same input are inserted by
    another request, chunk 1's send moves the start (``moved``), and the result
    checkpoints and sends. ``on`` copies at launch and lends the copy to the
    result, as the executor does."""
    pool = ReqToTokenPool(size=4, row_width=32, device="cpu", enable_memory_saver=False)
    kv = SWAKVPool(
        size=128,
        size_swa=64,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=8,
        swa_attention_layer_ids=[0],
        full_attention_layer_ids=[1],
        device="cpu",
    )
    allocator = _RecordingAllocator(
        size=128,
        size_swa=64,
        page_size=1,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=kv,
        need_sort=False,
        req_to_token_pool=pool,
    )
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            sliding_window_size=4,
            tree_core_backend=backend,
            tree_slots=tree_slots_of((ComponentType.FULL, ComponentType.SWA), window=4),
        )
    )
    kv_storage_of(pool, allocator).bind_window_retention(4, None)

    def insert(tokens):
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", tokens)), value=allocator.alloc(len(tokens))
            )
        )

    tokens = list(range(1, 5)) + list(range(500, 516))
    insert(tokens[:4])
    req = Req("rig", None, array("q", tokens), SamplingParams(max_new_tokens=1))
    pool.alloc([req])
    req.init_next_round_input(tree_cache=cache)
    assert req.kv.cache_protected_len == 4
    pool.write(
        (req.kv.req_pool_idx, slice(0, 4)), cache.path_device_indices(req.last_node)
    )
    req.extend_end = 4
    req.lock = cache.lock(req.last_node)
    req.disagg_kv_sender = sender = _HostSender()
    req.pending_bootstrap = not bootstrapped

    scheduler = _scheduler(cache, allocator, pool)
    scheduler.enable_staging = True
    scheduler.enable_unified_cache_external_linker = False
    scheduler.device_module = SimpleNamespace(Event=_Event, current_stream=lambda: None)
    queue = scheduler.disagg_prefill_bootstrap_queue
    queue.kv_manager.kv_args = SimpleNamespace(
        state_types=[StateType.SWA, StateType.SWA],
        # The second is the DFlash draft's KV in the target's window pool.
        state_sub_pools=[None, window_sub_pool_of(allocator)],
    )
    queue.kv_manager._dcp_pack_max_tokens = None
    queue.init_sender = partial(
        PrefillBootstrapQueue.init_sender,
        SimpleNamespace(_num_pages_to_send=lambda req, prefix: 0),
    )
    if bootstrapped:
        queue.init_sender(req, 0)

    def extend(end):
        pool.write(
            (req.kv.req_pool_idx, slice(req.extend_end, end)),
            allocator.alloc(end - req.extend_end),
        )
        req.kv.set_row_len(end)
        req.extend_end = end

    extend(12)
    scheduler.checkpoint_disagg_prefill(req)
    extend(20)
    copies = []
    if on:
        copies = scheduler.copy_last_sends_at_launch(
            SimpleNamespace(reqs=[req], chunked_req=None)
        )
        assert len(copies) == 1
    launch_row = pool.req_to_token[req.kv.req_pool_idx, :20].tolist()
    if sibling:
        insert(tokens[:sibling])
    if moved:
        scheduler.send_kv(req, end_idx=12)
    counts = list(launch_copy_counts)
    allocator.freed.clear()
    for r, copy in copies:
        r.kv_launch_copy = copy
    scheduler.checkpoint_disagg_prefill(req)
    if req.pending_bootstrap:
        scheduler.send_kv_on_transfer_info(req)
    else:
        scheduler.send_kv(req)
    req.kv_launch_copy = None
    counts = [now - before for now, before in zip(launch_copy_counts, counts)]
    return SimpleNamespace(
        sends=sender.sends,
        sent=[p for pages, _, _ in sender.sends for p in pages],
        events=sender.events,
        counts=counts,
        freed=set(allocator.freed),
        launch_row=launch_row,
        row=pool.req_to_token[req.kv.req_pool_idx, :20].tolist(),
    )


class TestPrefillSendProtection(CustomTestCase):
    def test_checkpoint_dedup_preserves_in_flight_pages(self):
        for backend in ("python", "rust"):
            with (
                self.subTest(backend=backend),
                get_context().override_server_args(
                    page_size=1, disable_overlap_schedule=True
                ),
            ):
                first, second = _drive(backend, (20, 28), sibling=True)
                self.assertFalse(
                    second.freed_in_flight, "checkpoint freed pages still being sent"
                )
                self.assertFalse(second.remapped)
                self.assertEqual((first.protected, first.sent), (12, 12))
                self.assertEqual(len(second.freed), 8)
                self.assertEqual((second.protected, second.sent), (28, 28))

    def test_long_branch_keeps_checkpointing_and_releasing_swa(self):
        ends = tuple(range(20, 125, 8))
        for backend in ("python", "rust"):
            with (
                self.subTest(backend=backend),
                get_context().override_server_args(
                    page_size=1, disable_overlap_schedule=True
                ),
                envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(True),
            ):
                steps = _drive(backend, ends, sibling=False, swa_size=40)
                self.assertEqual([s.sent for s in steps], [12, *ends[1:]])
                self.assertEqual([s.protected for s in steps], [12, *ends[1:]])
                self.assertTrue(
                    all(not s.freed_in_flight and not s.remapped for s in steps)
                )
                evicted = [s.swa_evicted for s in steps]
                self.assertEqual(evicted, sorted(evicted))
                self.assertGreater(evicted[-1], evicted[0])

    def test_unpublished_branch_keeps_releasing_swa(self):
        ends = tuple(range(20, 125, 8))
        for backend in ("python", "rust"):
            with (
                self.subTest(backend=backend),
                get_context().override_server_args(
                    page_size=1, disable_overlap_schedule=True
                ),
                envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(True),
                patch(
                    "sglang.srt.disaggregation.prefill._uses_write_through_cache",
                    return_value=True,
                ),
            ):
                published = _drive(
                    backend, ends, sibling=False, swa_size=40, unpublished=True
                )
                barred = _drive(
                    backend,
                    ends,
                    sibling=False,
                    swa_size=40,
                    unpublished=True,
                    skip_insert=True,
                )
                for steps in (published, barred):
                    self.assertEqual(
                        [s.swa_evicted for s in steps], [e - 5 for e in ends]
                    )
                self.assertEqual(
                    {(s.protected, s.branch_hit) for s in published}, {(12, 12)}
                )
                self.assertEqual(
                    {(s.protected, s.branch_hit) for s in barred}, {(4, 4)}
                )

    def test_send_boundaries(self):
        # end, sharing, skip_insert, protected, start, staging, expected; end 31
        # reaches the input's end, so that send is the last.
        cases = [
            (None, True, False, 11, 0, False, 8),
            (20, True, False, 11, 0, False, 8),
            (8, True, False, 20, 0, False, 8),
            (None, True, False, 24, 0, False, 24),
            (None, True, False, 0, 0, False, 0),
            (None, True, False, 4, 12, False, 12),
            (None, False, False, 0, 0, False, 24),
            (None, True, True, 0, 0, False, 24),
            (31, True, False, 0, 0, False, 31),
            (None, True, False, 19, 4, True, 12),
            (None, True, False, 7, 4, True, 4),
            (31, True, False, 0, 4, True, 31),
        ]
        for end, sharing, skip, protected, start, staging, expected in cases:
            with (
                self.subTest(case=(end, sharing, skip, protected, start, staging)),
                get_context().override_server_args(page_size=4, chunked_prefill_size=8),
            ):
                req = Req("boundary", None, array("q", range(31)), SamplingParams())
                req.kv.req_pool_idx = 0
                req.kv.protect_prefix(protected)
                req.skip_radix_cache_insert = skip
                req.extend_end = 24
                req.start_send_idx = req.disagg_decode_prefix_len = start
                req.disagg_kv_sender = sender = _Sender()
                scheduler = _scheduler(
                    SimpleNamespace(supports_prefix_sharing=lambda: sharing),
                    SimpleNamespace(
                        page_size=4,
                        translate_kv_indices_for_transfer=lambda x: x,
                        # A pool whose rows never move records no transfer.
                        storage=SimpleNamespace(
                            record_network_transfer=lambda *args, **kwargs: None
                        ),
                    ),
                    SimpleNamespace(req_to_token=torch.arange(32).reshape(1, -1)),
                )
                scheduler.enable_staging = staging
                scheduler.send_kv(req, end_idx=end)
                self.assertEqual(req.start_send_idx, expected)
                pages = [p for send in sender.sends for p in send]
                self.assertEqual(pages, list(range(start // 4, (expected + 3) // 4)))

    def test_empty_send_goes_out_only_when_last(self):
        # The last send carries the metadata and state, and the sender concludes
        # on it, so it goes out even with no pages left. Everything up to
        # extend_end is already sent; 31 is the input's end.
        for extend_end, sends in ((24, []), (31, [[]])):
            with (
                self.subTest(extend_end=extend_end),
                get_context().override_server_args(page_size=4, chunked_prefill_size=8),
            ):
                req = Req("empty", None, array("q", range(31)), SamplingParams())
                req.kv.req_pool_idx = 0
                req.extend_end = extend_end
                req.start_send_idx = req.disagg_decode_prefix_len = extend_end
                req.disagg_kv_sender = sender = _Sender()
                scheduler = _scheduler(
                    SimpleNamespace(supports_prefix_sharing=lambda: False),
                    SimpleNamespace(
                        page_size=4,
                        translate_kv_indices_for_transfer=lambda x: x,
                        storage=SimpleNamespace(
                            record_network_transfer=lambda *args, **kwargs: None
                        ),
                    ),
                    SimpleNamespace(req_to_token=torch.arange(32).reshape(1, -1)),
                )
                scheduler.send_kv(req)
                self.assertEqual(sender.sends, sends)

    def _rig(self, backend, **kwargs):
        with (
            get_context().override_server_args(
                page_size=1,
                chunked_prefill_size=8,
                disable_overlap_schedule=True,
                disaggregation_decode_allocation_policy="prefill_complete",
            ),
            envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(True),
        ):
            return _last_send(backend, on=False, **kwargs), _last_send(
                backend, on=True, **kwargs
            )

    def test_launch_copy_sends_what_the_result_reads(self):
        # A sibling inserting only what this request already put in the tree
        # (its own earlier chunk) rebinds nothing.
        for backend in ("python", "rust"):
            for bootstrapped, sibling in ((False, 0), (False, 12), (True, 0)):
                with self.subTest(
                    backend=backend, bootstrapped=bootstrapped, sibling=sibling
                ):
                    off, on = self._rig(
                        backend, bootstrapped=bootstrapped, sibling=sibling
                    )
                    self.assertEqual((off.counts, on.counts), ([0, 0, 0], [1, 0, 0]))
                    self.assertEqual([n for _, n, _ in on.sends], [8, 8, 4])
                    self.assertEqual(on.sends, off.sends)
                    self.assertEqual(on.sent, on.row)
                    # The window's rows, once per entry (target and draft).
                    _, _, (target, draft) = on.sends[-1]
                    self.assertEqual((len(target), draft), (4, target))
                    # One event, recorded at launch, gates every segment.
                    self.assertEqual(len({id(e) for e in on.events}), 1)
                    self.assertEqual(len({id(e) for e in off.events}), 3)

    def test_rebinding_insert_takes_the_re_read(self):
        # Another request inserts [0, 16) after the launch: the final insert
        # rebinds [12, 16), from the protected prefix's end, to its pages and
        # frees this request's, which the copy holds.
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                off, on = self._rig(backend, sibling=16)
                freed_own = set(on.launch_row[12:16])
                self.assertLessEqual(freed_own, on.freed)
                self.assertFalse(set(on.sent) & freed_own, "sent freed pages")
                self.assertNotEqual(on.row[12:16], on.launch_row[12:16])
                self.assertEqual(on.sent, on.row)
                self.assertEqual(on.counts, [0, 1, 0])
                self.assertEqual(on.sends, off.sends)

    def test_moved_start_takes_the_re_read(self):
        # Chunk 1's send, processed after chunk 2's launch, moves the start.
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                off, on = self._rig(backend, bootstrapped=True, moved=True)
                self.assertEqual(on.counts, [0, 0, 1])
                self.assertEqual([n for _, n, _ in on.sends], [8, 8, 4])
                self.assertEqual(on.sends, off.sends)
                self.assertEqual(on.sent, on.row)

    def test_unaligned_decode_prefix_fails_the_room(self):
        for prefix, fails in ((8, False), (6, True)):
            with self.subTest(prefix=prefix):
                manager = SimpleNamespace(
                    req_to_decode_prefix_len={7: prefix},
                    kv_args=SimpleNamespace(page_size=4),
                    record_failure=Mock(),
                    update_status=Mock(),
                )
                sender = SimpleNamespace(kv_mgr=manager, bootstrap_room=7)
                self.assertEqual(CommonKVSender.pop_decode_prefix_len(sender), prefix)
                if fails:
                    manager.update_status.assert_called_once_with(7, KVPoll.Failed)
                else:
                    manager.update_status.assert_not_called()


if __name__ == "__main__":
    unittest.main()
