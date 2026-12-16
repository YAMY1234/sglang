"""Keep chunked KV transfers alive across radix-cache checkpoints."""

import itertools
import unittest
from array import array
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll, StateType
from sglang.srt.disaggregation.common.conn import CommonKVSender
from sglang.srt.disaggregation.decode import hit_prefix_landing_enabled
from sglang.srt.disaggregation.prefill import (
    HitPrefixReleaseStats,
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
    _hit_prefix_release_enabled,
)
from sglang.srt.disaggregation.utils import setup_state_kv_args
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
        self.aborted = False

    def get_max_transfer_tokens(self):
        return None

    def abort(self):
        self.aborted = True

    def init(self, num_pages, metadata_buffer_index):
        self.num_pages = num_pages

    def send(self, page_indices, state_indices=None, num_kv_tokens=None):
        pages = np.asarray(page_indices).reshape(-1).tolist()
        self.in_flight.update(pages)
        self.sends.append(pages)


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
        ),
        hit_prefix_stats=HitPrefixReleaseStats(),
    )
    scheduler.disagg_prefill_pending_chunk_rids = set()
    return scheduler


def _pools(backend, *, swa_size=128):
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
    return pool, allocator, cache


def _drive(
    backend, chunk_ends, *, sibling, swa_size=128, unpublished=False, skip_insert=False
):
    pool, allocator, cache = _pools(backend, swa_size=swa_size)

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


def _hit_prefix_req(
    pool, allocator, cache, *, prompt_len=16, hit_len=8, window_freed=12
):
    """A finished prefill whose first hit_len tokens were loaded from host and
    whose window freed its pages of [0, window_freed), as retire_window does."""
    req = Req("hit", None, array("q", range(prompt_len)), SamplingParams())
    pool.alloc([req])
    req.init_next_round_input(tree_cache=cache)
    slots = allocator.alloc(prompt_len)
    pool.write((req.kv.req_pool_idx, slice(0, prompt_len)), slots)
    req.kv.set_row_len(prompt_len)
    req.lock = cache.lock(req.last_node)
    req.skip_radix_cache_insert = True
    req.host_hit_length = req.host_loaded_length = hit_len
    allocator.free_swa_segment(slots[:window_freed], start_pos=0)
    req.kv.set_evicted_seqlen(window_sub_pool_of(allocator), window_freed)
    req.disagg_kv_sender = MagicMock()
    return req


def _release_scheduler(backend="python"):
    pool, allocator, cache = _pools(backend)
    scheduler = _scheduler(cache, allocator, pool)
    scheduler.disagg_release_hit_prefix = True
    return scheduler, pool, allocator, cache


def _complete(scheduler, req):
    """A stage's work for a request at prefill complete, but its last send."""
    scheduler._mark_prefill_complete(
        req, scheduler._release_hit_prefix_if_enabled(req)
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

    def test_released_hit_prefix_frees_full_pages_once(self):
        """At prefill complete the stage frees only the full pages of the loaded
        hit prefix and tells decode its length; the window keeps every unit it
        holds, and the final release frees the rest of the row, nothing twice."""
        for backend in ("python", "rust"):
            with (
                self.subTest(backend=backend),
                get_context().override_server_args(page_size=1),
            ):
                scheduler, pool, allocator, cache = _release_scheduler(backend)
                req = _hit_prefix_req(pool, allocator, cache)
                row = pool.req_to_token[req.kv.req_pool_idx, :16].tolist()
                swa_free = allocator.swa_attn_allocator.available_size()
                full_free = allocator.full_attn_allocator.available_size()

                _complete(scheduler, req)
                req.disagg_kv_sender.claim_released_prefix.assert_called_once_with(8)
                req.disagg_kv_sender.mark_prefill_complete.assert_called_once_with(
                    released_prefix_len=8
                )
                self.assertEqual(allocator.freed, set(row[:8]))
                self.assertEqual(req.kv.released_prefix_len, 8)
                self.assertEqual(
                    allocator.swa_attn_allocator.available_size(), swa_free
                )
                self.assertEqual(
                    allocator.full_attn_allocator.available_size(), full_free + 8
                )

                allocator.freed.clear()
                release_kv_cache(req, cache, checkpoint=False)
                self.assertEqual(allocator.freed, set(row[8:]))
                self.assertEqual(
                    allocator.full_attn_allocator.available_size(), full_free + 16
                )
                self.assertEqual(
                    allocator.swa_attn_allocator.available_size(), swa_free + 4
                )

    def test_released_hit_prefix_stops_at_a_live_window_page(self):
        """A full page whose window peer is still held stays: the allocator
        pairs the two by the full index, so the release stops at the window's
        cursor; a window that never frees below a floor releases nothing."""
        for window_freed, floor, released in ((6, 0, 6), (12, 4, 0)):
            with (
                self.subTest(window_freed=window_freed, floor=floor),
                get_context().override_server_args(page_size=1),
            ):
                scheduler, pool, allocator, cache = _release_scheduler()
                req = _hit_prefix_req(
                    pool, allocator, cache, window_freed=window_freed
                )
                req.kv.shield_window_prefill(floor)
                swa_free = allocator.swa_attn_allocator.available_size()
                row = pool.req_to_token[req.kv.req_pool_idx, :16].tolist()

                self.assertEqual(scheduler._release_hit_prefix(req), released)
                self.assertEqual(allocator.freed, set(row[:released]))
                self.assertEqual(
                    allocator.swa_attn_allocator.available_size(), swa_free
                )

    def test_released_hit_prefix_stops_where_decode_cannot_land_it(self):
        """Hit pages past the landable length rest where decode cannot read
        them: prefill frees and announces only the head before them and sends
        the rest; with nothing landable it frees nothing."""
        for landable, released in ((4, 4), (0, 0), (None, 8), (12, 8)):
            with (
                self.subTest(landable=landable),
                get_context().override_server_args(page_size=1),
            ):
                scheduler, pool, allocator, cache = _release_scheduler()
                req = _hit_prefix_req(pool, allocator, cache)
                req.disagg_hit_prefix_landable_len = landable
                row = pool.req_to_token[req.kv.req_pool_idx, :16].tolist()

                _complete(scheduler, req)
                sent = req.disagg_kv_sender.mark_prefill_complete
                if released:
                    sent.assert_called_once_with(released_prefix_len=released)
                else:
                    sent.assert_called_once_with()
                self.assertEqual(allocator.freed, set(row[:released]))
                self.assertEqual(req.kv.released_prefix_len, released)
                stats = scheduler.disagg_prefill_bootstrap_queue.hit_prefix_stats
                self.assertEqual(stats.capped_reqs, int(0 < released < 8))

    def test_hit_prefix_is_kept_unless_decode_can_land_it(self):
        """Prefill keeps the loaded prefix of a request that may still insert
        it into its tree, shares it with the tree, cannot be recomputed from
        token ids, or is the recompute after a failed landing; and with the
        switch off it never looks."""
        cases = {
            "tree insert": lambda req, s: setattr(
                req, "skip_radix_cache_insert", False
            ),
            "tree owned": lambda req, s: req.kv.protect_prefix(4),
            "multimodal": lambda req, s: setattr(req, "multimodal_inputs", object()),
            "landing retry": lambda req, s: setattr(
                req, "disagg_keep_hit_prefix", True
            ),
            "switch off": lambda req, s: setattr(
                s, "disagg_release_hit_prefix", False
            ),
        }
        for name, apply in cases.items():
            with (
                self.subTest(case=name),
                get_context().override_server_args(page_size=1),
            ):
                scheduler, pool, allocator, cache = _release_scheduler()
                req = _hit_prefix_req(pool, allocator, cache)
                apply(req, scheduler)
                with patch.object(
                    SchedulerDisaggregationPrefillMixin,
                    "_release_hit_prefix",
                    wraps=scheduler._release_hit_prefix,
                ) as release:
                    _complete(scheduler, req)
                req.disagg_kv_sender.mark_prefill_complete.assert_called_once_with()
                self.assertEqual(allocator.freed, set())
                self.assertEqual(req.kv.released_prefix_len, 0)
                self.assertEqual(release.called, name != "switch off")
                stats = scheduler.disagg_prefill_bootstrap_queue.hit_prefix_stats
                self.assertEqual(stats.kept_reqs, int(name == "landing retry"))

    def test_pp_stages_free_the_same_hit_prefix(self):
        """Every PP stage frees its own layers' full pages of the same [0, K)
        from the request fields stage 0 relayed, and announces the same K."""
        with get_context().override_server_args(page_size=1):
            announced = []
            for stage in range(4):
                scheduler, pool, allocator, cache = _release_scheduler()
                # Stages place their rows differently; the lengths are relayed.
                allocator.alloc(stage)
                req = _hit_prefix_req(pool, allocator, cache, hit_len=10)
                req.disagg_hit_prefix_landable_len = 9
                row = pool.req_to_token[req.kv.req_pool_idx, :16].tolist()
                _complete(scheduler, req)
                announced.append(
                    req.disagg_kv_sender.mark_prefill_complete.call_args.kwargs
                )
                self.assertEqual(allocator.freed, set(row[:9]))
            self.assertEqual(announced, [{"released_prefix_len": 9}] * 4)

    def test_release_switch_takes_only_configurations_that_can_land(self):
        """Off by default; on, it needs prefill_complete, no write-through
        cache, full attention and SWA windows only, and at most one window; a
        staging buffer is fine."""
        cache = SimpleNamespace(window_sub_pools=lambda: (("swa", 4),))
        manager = SimpleNamespace(kv_args=SimpleNamespace(state_types=[StateType.SWA]))
        disagg = SimpleNamespace(
            disaggregation_decode_allocation_policy="prefill_complete"
        )

        def enabled(*, state_types=(StateType.SWA,), windows=1):
            manager.kv_args.state_types = list(state_types)
            cache.window_sub_pools = lambda: (("swa", 4),) * windows
            with patch(
                "sglang.srt.disaggregation.prefill.get_disagg", return_value=disagg
            ):
                return _hit_prefix_release_enabled(cache, manager)

        self.assertFalse(enabled())
        with envs.SGLANG_DISAGG_HIT_PREFIX_FROM_SOURCE.override(True):
            self.assertTrue(enabled())
            self.assertTrue(enabled(state_types=()))
            with envs.SGLANG_DISAGG_STAGING_BUFFER.override(True):
                self.assertTrue(enabled())
            self.assertFalse(enabled(windows=2))
            self.assertFalse(enabled(state_types=(StateType.SWA, StateType.MAMBA)))
            self.assertFalse(enabled(state_types=(StateType.DSA,)))
            disagg.disaggregation_decode_allocation_policy = "early"
            self.assertFalse(enabled())

    def test_release_and_landing_take_the_muse_spark_pd_layout(self):
        """A hybrid full/SWA target whose DFLASH draft keeps its KV in the
        target's SWA slots registers one more SWA entry and no full-attention
        buffer. Prefill stages with and without the draft, staging on, release;
        an attention-TP decode without staging, radix, host receive or a
        unified pool lands."""
        with get_context().override_server_args(page_size=1):
            pool, allocator, cache = _pools("python")
            draft = SWAKVPool(
                size=256,
                size_swa=128,
                page_size=1,
                dtype=torch.bfloat16,
                head_num=1,
                head_dim=8,
                swa_attention_layer_ids=[0, 1],
                full_attention_layer_ids=[],
                device="cpu",
            )
            draft.dflash_draft_window = True
            draft.dflash_draft_window_total_kv_heads = 1
            stages = {}
            for name, draft_pool in (("without draft", None), ("with draft", draft)):
                stages[name] = kv_args = KVArgs()
                setup_state_kv_args(
                    kv_args,
                    kv_storage_of(pool, allocator),
                    draft_pool,
                    2,
                    window_tails={"swa": 4},
                )
        self.assertEqual(stages["with draft"].state_types, [StateType.SWA] * 2)
        # No draft KV rides the full-attention pages of [0, K).
        self.assertEqual(draft.get_contiguous_buf_infos()[0], [])
        disagg = SimpleNamespace(
            disaggregation_decode_allocation_policy="prefill_complete",
            disaggregation_decode_enable_radix_cache=False,
            disaggregation_decode_host_receive_threshold=1.0,
        )
        decode = "sglang.srt.disaggregation.decode"
        with (
            envs.SGLANG_DISAGG_HIT_PREFIX_FROM_SOURCE.override(True),
            patch("sglang.srt.disaggregation.prefill.get_disagg", return_value=disagg),
            patch(f"{decode}.get_disagg", return_value=disagg),
            patch(
                f"{decode}.get_parallel",
                return_value=SimpleNamespace(attn_tp_size=4, attn_cp_size=1, pp_size=1),
            ),
            patch(
                f"{decode}.get_memory",
                return_value=SimpleNamespace(enable_unified_memory=False),
            ),
        ):
            with envs.SGLANG_DISAGG_STAGING_BUFFER.override(True):
                for name, kv_args in stages.items():
                    with self.subTest(name):
                        manager = SimpleNamespace(kv_args=kv_args)
                        self.assertTrue(_hit_prefix_release_enabled(cache, manager))
            self.assertTrue(
                hit_prefix_landing_enabled(state_types=stages["with draft"].state_types)
            )

    def test_send_fails_when_decode_asks_below_the_released_prefix(self):
        """Prefill never reads pages of a released prefix: a decode that asks
        for less than it fails the request (counted), one that asks for the
        rest gets it."""
        for decode_prefix_len, expected_pages in ((4, None), (8, [2, 3, 4, 5])):
            with (
                self.subTest(decode_prefix_len=decode_prefix_len),
                get_context().override_server_args(page_size=4, chunked_prefill_size=8),
            ):
                req = Req("released", None, array("q", range(24)), SamplingParams())
                req.kv.req_pool_idx = 0
                req.kv.release_prefix(8)
                req.skip_radix_cache_insert = True
                req.extend_end = 24
                req.start_send_idx = req.disagg_decode_prefix_len = decode_prefix_len
                req.disagg_kv_sender = sender = _Sender()
                scheduler = _scheduler(
                    SimpleNamespace(supports_prefix_sharing=lambda: True),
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
                pages = [p for send in sender.sends for p in send]
                stats = scheduler.disagg_prefill_bootstrap_queue.hit_prefix_stats
                if expected_pages is None:
                    self.assertEqual(pages, [])
                    self.assertTrue(sender.aborted and req.finished())
                    self.assertEqual(stats.send_refused, 1)
                else:
                    self.assertEqual(pages, expected_pages)
                    self.assertFalse(sender.aborted or req.finished())
                    self.assertEqual(stats.send_refused, 0)

    def test_last_send_starts_past_the_released_prefix(self):
        """A last send built before decode's transfer info, as every PP stage
        may build one, starts at the released K like one built from decode's
        prefix K; with nothing released it starts at decode's prefix. A staging
        prefill splits it on 8-token slots based at that start."""
        for released, eager, staging in itertools.product(
            (8, 4, 0), (True, False), (False, True)
        ):
            with (
                self.subTest(released=released, eager=eager, staging=staging),
                get_context().override_server_args(page_size=4, chunked_prefill_size=8),
            ):
                req = Req("eager", None, array("q", range(24)), SamplingParams())
                req.kv.req_pool_idx = 0
                req.kv.release_prefix(released)
                req.skip_radix_cache_insert = True
                req.extend_end = 24
                req.disagg_kv_sender = sender = _Sender()
                scheduler = _scheduler(
                    SimpleNamespace(supports_prefix_sharing=lambda: True),
                    SimpleNamespace(
                        page_size=4,
                        translate_kv_indices_for_transfer=lambda x: x,
                        storage=SimpleNamespace(
                            record_network_transfer=lambda *args, **kwargs: None
                        ),
                    ),
                    SimpleNamespace(req_to_token=torch.arange(32).reshape(1, -1)),
                )
                scheduler.enable_staging = staging
                queue = scheduler.disagg_prefill_bootstrap_queue
                queue.scheduler = scheduler
                for name in ("init_sender", "_num_pages_to_send"):
                    method = getattr(PrefillBootstrapQueue, name)
                    setattr(queue, name, MethodType(method, queue))
                if eager:
                    scheduler.send_kv_on_transfer_info(req)
                else:
                    queue.init_sender(req, released)
                    scheduler.send_kv(req)
                pages = list(range(released // 4, 6))
                expected = (
                    [pages[i : i + 2] for i in range(0, len(pages), 2)]
                    if staging
                    else [pages]
                )
                self.assertEqual(sender.sends, expected)
                self.assertEqual(sender.num_pages, 6 - released // 4)
                self.assertFalse(sender.aborted)

    def test_window_payload_keeps_the_whole_tail_below_a_released_prefix(self):
        """Decode lands only the full pages of a released prefix and holds none
        of its window, so the window payload starts where it would without a
        prefix, even where the tail reaches below K."""
        for released, decode_prefix_len, token_start in ((20, 20, 0), (0, 8, 8)):
            with (
                self.subTest(released=released),
                get_context().override_server_args(page_size=4, chunked_prefill_size=8),
            ):
                req = Req("window", None, array("q", range(24)), SamplingParams())
                req.kv.req_pool_idx = 0
                req.kv.release_prefix(released)
                req.skip_radix_cache_insert = True
                req.extend_end = 24
                req.start_send_idx = req.disagg_decode_prefix_len = decode_prefix_len
                req.disagg_kv_sender = sender = _Sender()
                starts = []

                def resume_units(sub_pool, req, *, token_start, token_boundary):
                    starts.append(token_start)
                    return SimpleNamespace(unit_ids=torch.arange(2))

                scheduler = _scheduler(
                    SimpleNamespace(supports_prefix_sharing=lambda: True),
                    SimpleNamespace(
                        page_size=4,
                        translate_kv_indices_for_transfer=lambda x: x,
                        target_window_pool=lambda: "swa",
                        storage=SimpleNamespace(
                            record_network_transfer=lambda *args, **kwargs: None,
                            resume_units=resume_units,
                        ),
                    ),
                    SimpleNamespace(req_to_token=torch.arange(32).reshape(1, -1)),
                )
                scheduler.disagg_prefill_bootstrap_queue.kv_manager.kv_args = (
                    SimpleNamespace(state_types=[StateType.SWA], state_sub_pools=["swa"])
                )
                scheduler.send_kv(req)
                self.assertEqual(starts, [token_start])
                self.assertFalse(sender.aborted)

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
