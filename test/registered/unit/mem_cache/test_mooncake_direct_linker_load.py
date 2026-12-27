"""Unit tests for the Mooncake direct linker's grouped, concurrent layer loads."""

import ctypes
import threading
import time
import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError, wait
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, MLATokenToKVPool
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache import unified_cache_linker
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    TransferReady,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

SLICE = 10


class FakePool:
    def __init__(self, skip_layers=()):
        self.skip_layers = set(skip_layers)

    def prepare_locations(self, host_indices):
        return list(host_indices)

    def get_prepared_layers_range_meta(self, locations, layers):
        layers = [layer for layer in layers if layer not in self.skip_layers]
        if not layers:
            return None
        ptrs = [[(row, layer) for layer in layers] for row in locations]
        sizes = [[SLICE] * len(layers) for _ in locations]
        offsets = [[layer * SLICE for layer in layers] for _ in locations]
        return ptrs, sizes, offsets


class FakeStore:
    def __init__(self, delay=None, fail_key=None):
        self.delay = delay or (lambda keys: 0)
        self.fail_key = fail_key
        self.lock = threading.Lock()
        self.ranges = []
        self.calls = []
        self.events = []

    def batch_get_session_start(self, keys):
        return [0] * len(keys)

    def batch_get_session_end(self, keys):
        with self.lock:
            self.events.append(("end", time.monotonic()))

    def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
        time.sleep(self.delay(keys))
        with self.lock:
            self.calls.append(list(keys))
            for key, key_ptrs, key_sizes, key_offsets in zip(
                keys, ptrs, sizes, offsets
            ):
                assert len(key_ptrs) == len(key_sizes) == len(key_offsets)
                assert all(size == SLICE for size in key_sizes)
                for ptr, offset in zip(key_ptrs, key_offsets):
                    self.ranges.append((key, ptr, offset))
            self.events.append(("get", time.monotonic()))
        if self.fail_key in keys:
            return [0] * len(keys)
        return [sum(item) for item in sizes]


class FakeStorage:
    def __init__(self, store):
        self.store = store

    def _get_hybrid_page_component_keys(self, keys, transfer):
        return keys, None

    def _tag_keys(self, keys):
        return keys

    def start_get_sessions(self, keys):
        return self.store.batch_get_session_start(keys)


class RecordingCounter(LayerWiseLoadCounter):
    def __init__(self, num_layers):
        super().__init__(num_layers)
        self.order = []

    def complete(self, index, layer):
        self.order.append(layer)
        super().complete(index, layer)


def make_linker(store, *, num_layers, layer_group, threads, pools):
    linker = object.__new__(MooncakeDirectLinker)
    linker.num_layers = num_layers
    linker.load_layer_group = layer_group
    linker.load_threads = threads
    linker.load_io_executor = ThreadPoolExecutor(threads)
    linker.pools = pools
    linker.storage = FakeStorage(store)
    linker.layer_done_counter = RecordingCounter(num_layers)
    linker.staging = None
    return linker


def transfer(name, keys):
    return PoolTransfer(name=name, keys=keys, host_indices=list(range(len(keys))))


def load(linker, request_transfers):
    index = linker.layer_done_counter.update_producer()
    linker.load_layer_wise(index, request_transfers)
    return index


class TestGroupedLoad(CustomTestCase):
    def test_every_layer_range_is_read_once_per_key(self):
        store = FakeStore()
        linker = make_linker(
            store,
            num_layers=5,
            layer_group=2,
            threads=2,
            pools={PoolName.KV: FakePool(), PoolName.INDEXER: FakePool({1, 2})},
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        keys = [f"k{i}" for i in range(3)]
        index = load(
            linker,
            [[transfer(PoolName.KV, keys), transfer(PoolName.INDEXER, keys[:2])]],
        )
        self.assertTrue(linker.layer_done_counter.finish(index))
        expected = [
            (key, (row, layer), layer * SLICE)
            for row, key in enumerate(keys)
            for layer in range(5)
        ] + [
            (key, (row, layer), layer * SLICE)
            for row, key in enumerate(keys[:2])
            for layer in (0, 3, 4)
        ]
        self.assertCountEqual(store.ranges, expected)
        # Groups of two layers carry two ranges per key; keys split over two threads.
        self.assertTrue(all(len(call) <= 2 for call in store.calls))
        self.assertEqual(linker.layer_done_counter.order, [0, 1, 2, 3, 4])

    def test_layers_complete_in_order_when_later_groups_finish_first(self):
        store = FakeStore(delay=lambda keys: 0.05 if keys == ["k0"] else 0)
        linker = make_linker(
            store,
            num_layers=4,
            layer_group=1,
            threads=4,
            pools={PoolName.KV: FakePool()},
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        index = load(linker, [[transfer(PoolName.KV, ["k0"])]])
        self.assertTrue(linker.layer_done_counter.finish(index))
        self.assertEqual(linker.layer_done_counter.order, [0, 1, 2, 3])

    def test_landed_groups_complete_before_later_groups_are_submitted(self):
        submitted = []
        last_submit = threading.Event()
        release = threading.Event()

        linker = make_linker(
            FakeStore(),
            num_layers=3,
            layer_group=1,
            threads=2,
            pools={PoolName.KV: FakePool()},
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        submit = linker.load_io_executor.submit

        def recording_submit(*args):
            if len(submitted) == 1:
                # Group 0's reads land while group 1 is being submitted.
                wait(list(submitted), timeout=5)
            elif len(submitted) == 2:
                last_submit.set()
                if not release.wait(5):
                    raise TimeoutError("Last group was not released")
            future = submit(*args)
            submitted.append(future)
            return future

        counter = linker.layer_done_counter
        index = counter.update_producer()
        with patch.object(linker.load_io_executor, "submit", recording_submit):
            with ThreadPoolExecutor(1) as loader:
                loading = loader.submit(
                    linker.load_layer_wise, index, [[transfer(PoolName.KV, ["k0"])]]
                )
                try:
                    self.assertTrue(last_submit.wait(5))
                    # Layer 0 completes while the load thread still submits layer 2.
                    counter.futures[index][0].result(timeout=5)
                    self.assertFalse(counter.futures[index][2].done())
                finally:
                    release.set()
                loading.result(timeout=5)
        self.assertTrue(counter.finish(index))
        self.assertEqual(counter.order, [0, 1, 2])

    def test_failed_group_keeps_later_groups_unpublished(self):
        store = FakeStore(
            delay=lambda keys: 0.05 if keys == ["k0"] else 0, fail_key="k0"
        )
        linker = make_linker(
            store,
            num_layers=3,
            layer_group=1,
            threads=3,
            pools={
                PoolName.KV: FakePool(skip_layers={1, 2}),
                PoolName.INDEXER: FakePool({0}),
            },
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        index = load(
            linker,
            [[transfer(PoolName.KV, ["k0"]), transfer(PoolName.INDEXER, ["i0"])]],
        )
        # Layers 1-2 land before layer 0 fails, but never complete ahead of it.
        self.assertFalse(linker.layer_done_counter.finish(index))
        self.assertEqual(linker.layer_done_counter.order, [])

    def test_failure_waits_for_inflight_reads_before_releasing_consumers(self):
        """Failed loads must stop writing before consumers can recycle their rows."""
        # Range-building failures happen before any read; see TestLoadFence.
        for failure in ("read", "submit"):
            with self.subTest(failure=failure):
                self._check_failure_drains_reads(failure)

    def _check_failure_drains_reads(self, failure):
        slow_started = threading.Event()
        release_slow = threading.Event()
        failure_triggered = threading.Event()

        def fail():
            if not slow_started.wait(5):
                raise TimeoutError("Slow read did not start")
            failure_triggered.set()
            raise RuntimeError("Injected load failure")

        class BlockingStore(FakeStore):
            def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
                if keys == ["slow"]:
                    slow_started.set()
                    if not release_slow.wait(5):
                        raise TimeoutError("Slow read was not released")
                else:
                    fail()
                return super().batch_get_into_multi_buffer_ranges(
                    keys, ptrs, sizes, offsets
                )

        store = BlockingStore()
        pools = {PoolName.KV: FakePool()}
        keys = ["bad", "slow"] if failure == "read" else ["slow", "bad"]
        transfers = [transfer(PoolName.KV, keys)]
        linker = make_linker(store, num_layers=1, layer_group=1, threads=2, pools=pools)
        self.addCleanup(linker.load_io_executor.shutdown)
        submit = linker.load_io_executor.submit

        def submit_or_fail(fn, name, keys, *args):
            if failure == "submit" and keys == ["bad"]:
                fail()
            return submit(fn, name, keys, *args)

        index = linker.layer_done_counter.update_producer()
        with patch.object(linker.load_io_executor, "submit", submit_or_fail):
            with ThreadPoolExecutor(2) as consumers:
                loading = consumers.submit(linker.load_layer_wise, index, [transfers])
                finishing = consumers.submit(linker.finish_layer_wise_loading, index)
                try:
                    self.assertTrue(failure_triggered.wait(5))
                    # The failed request still owns rows that the slow read writes.
                    with self.assertRaises(TimeoutError):
                        finishing.result(timeout=0.1)
                    self.assertFalse(any(kind == "end" for kind, _ in store.events))
                finally:
                    release_slow.set()
                loading.result(timeout=5)
                self.assertFalse(finishing.result(timeout=5))

        self.assertEqual(linker.layer_done_counter.order, [])
        last_get = max(t for kind, t in store.events if kind == "get")
        first_end = min(t for kind, t in store.events if kind == "end")
        self.assertGreater(first_end, last_get)


class TestLoadFence(CustomTestCase):
    def test_locations_resolve_before_the_forward_and_reads_follow_it(self):
        order = []

        class Event:
            def __init__(self, name):
                self.name = name

            def synchronize(self):
                order.append(self.name)

        class Pool(FakePool):
            def prepare_locations(self, host_indices):
                order.append("prepare")
                return super().prepare_locations(host_indices)

        class Store(FakeStore):
            def batch_get_session_start(self, keys):
                order.append("start")
                return super().batch_get_session_start(keys)

            def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
                order.append("get")
                return super().batch_get_into_multi_buffer_ranges(
                    keys, ptrs, sizes, offsets
                )

        linker = make_linker(
            Store(),
            num_layers=2,
            layer_group=1,
            threads=1,
            pools={PoolName.KV: Pool(), PoolName.INDEXER: Pool()},
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        index = linker.layer_done_counter.update_producer()
        linker.load_layer_wise(
            index,
            [[transfer(PoolName.KV, ["k0", "k1"]), transfer(PoolName.INDEXER, ["i0"])]],
            TransferReady(Event("indices"), Event("forward")),
        )
        self.assertTrue(linker.layer_done_counter.finish(index))
        # Locations wait only for the indices; sessions and reads wait for the forward.
        self.assertEqual(order[:3], ["indices", "prepare", "prepare"])
        forward = order.index("forward")
        self.assertEqual(order[forward + 1 :], ["start"] + ["get"] * 4)

    def test_a_load_waits_only_for_forwards_whose_pages_were_freed(self):
        """Waiting for every launched forward starts a load's reads after the
        compute they should hide under; waiting for none lets a read land in a
        freed page that its forward still uses."""
        streams = []

        class Event:
            def record(self, stream=None):
                self.stream = stream

            def synchronize(self):
                streams.append(self.stream)

        def waits(linker):
            streams.clear()
            linker.record_load_ready().synchronize()
            return list(streams)

        linker = make_linker(
            FakeStore(), num_layers=1, layer_group=1, threads=1, pools={}
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        linker.forward_stream = "forward"
        with patch.object(
            unified_cache_linker, "device_module", SimpleNamespace(Event=Event)
        ):
            self.assertEqual(waits(linker), [None, "forward"])
            linker.reports_inflight_frees = True
            self.assertEqual(waits(linker), [None])
            linker.hold_loads()
            self.assertEqual(waits(linker), [None, "forward"])

    def test_range_building_finishes_before_the_forward_fence(self):
        """Reads are built before the fence; a build failure reads nothing."""
        for fail_layer in (None, 2):
            with self.subTest(fail_layer=fail_layer):
                events = []

                class Event:
                    def __init__(self, name):
                        self.name = name

                    def synchronize(self):
                        events.append(self.name)

                class Pool(FakePool):
                    def get_prepared_layers_range_meta(self, locations, layers):
                        events.append("build")
                        if fail_layer in layers:
                            raise RuntimeError("Injected range build failure")
                        return super().get_prepared_layers_range_meta(locations, layers)

                class Store(FakeStore):
                    def batch_get_session_start(self, keys):
                        events.append("start")
                        return super().batch_get_session_start(keys)

                    def batch_get_session_end(self, keys):
                        events.append("end")
                        super().batch_get_session_end(keys)

                store = Store()
                linker = make_linker(
                    store,
                    num_layers=3,
                    layer_group=1,
                    threads=2,
                    pools={PoolName.KV: Pool()},
                )
                self.addCleanup(linker.load_io_executor.shutdown)
                index = linker.layer_done_counter.update_producer()
                linker.load_layer_wise(
                    index,
                    [[transfer(PoolName.KV, ["k0", "k1"])]],
                    TransferReady(Event("indices"), Event("forward")),
                )
                landed = linker.layer_done_counter.finish(index)
                if fail_layer is None:
                    self.assertTrue(landed)
                    # The fence waits on the indices again, then the forward.
                    self.assertEqual(
                        events,
                        ["indices"]
                        + ["build"] * 3
                        + ["indices", "forward", "start", "end"],
                    )
                    self.assertEqual(len(store.calls), 6)
                else:
                    # Nothing was read or opened, and every layer is failed.
                    self.assertFalse(landed)
                    self.assertEqual(events, ["indices"] + ["build"] * 3)
                    self.assertEqual(store.calls, [])
                    self.assertEqual(linker.layer_done_counter.order, [])


class TestOffloadOrder(CustomTestCase):
    def test_offloads_with_nothing_to_write_ack_after_earlier_offloads(self):
        """An offload with nothing to write on this rank used to ACK before earlier
        queued offloads, so the cross-rank count released nodes still being written."""
        linker = object.__new__(MooncakeDirectLinker)
        linker.offload_queue, linker.offload_results = Queue(), Queue()
        linker.offload_pools = {PoolName.MAMBA}
        linker.page_size, linker.stats = 1, {"offload": 0}
        linker.freeze_gc_once = lambda: None
        linker.record_transfer_ready = lambda: SimpleNamespace(synchronize=lambda: None)
        linker.pool_group = SimpleNamespace(
            resolve_transfers=lambda transfers, allow_partial: transfers
        )
        linker.storage = MagicMock()
        linker.storage.batch_set_v2.return_value = {PoolName.MAMBA: [False]}
        kv = PoolTransfer(PoolName.KV, keys=["k"])
        mamba = PoolTransfer(PoolName.MAMBA, keys=["k"])
        self.assertTrue(linker.offload([kv, mamba]))
        self.assertTrue(linker.offload([kv]))
        self.assertEqual(linker.offload_results.qsize(), 0)
        linker.offload_queue.put(None)
        linker.offload_thread_func()
        self.assertEqual(
            [linker.pop_completed_offload() for _ in range(2)], [False, True]
        )
        linker.storage.batch_set_v2.assert_called_once_with([mamba], None)


class TestPPLookup(CustomTestCase):
    def test_later_stage_lookup_queries_only_its_own_keys(self):
        linker = object.__new__(MooncakeDirectLinker)
        linker.pp_rank = 1
        linker.pp_stage_suffixes = [{}, {}]
        linker.stats = defaultdict(int)
        linker.pool_group = SimpleNamespace(
            resolve_transfers=lambda transfers: transfers
        )
        queried = []

        def batch_exists_v2(keys, transfers):
            queried.append(list(keys))
            return SimpleNamespace(restorable_prefix_pages=[1, 2])

        linker.storage = SimpleNamespace(batch_exists_v2=batch_exists_v2)
        kv = transfer(PoolName.KV, ["k0", "k1"])
        self.assertEqual(linker.lookup("rid", [kv]), [1, 2])
        self.assertEqual(queried, [["k0", "k1"]])


PAGE = 64


class ByteStore:
    """Objects by key, with Mooncake's ranged get."""

    def __init__(self):
        self.objects = {}

    def batch_get_session_start(self, keys):
        return [0 if key in self.objects else -704 for key in keys]

    def batch_get_session_end(self, keys):
        pass

    def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
        for key, *ranges in zip(keys, ptrs, sizes, offsets):
            for ptr, size, offset in zip(*ranges):
                data = self.objects[key][offset : offset + size]
                ctypes.memmove(ptr, data, len(data))
        return [sum(item) for item in sizes]


class ByteStorage(MooncakeStore):
    """Mooncake's object keys over a ByteStore."""

    def __init__(self, store, *, suffix):
        self.store = store
        self.mla_suffix = suffix
        self.pool_suffixes = {}
        self.unified_suffixes = None

    def _tag_keys(self, keys):
        return keys

    def _batch_exist(self, keys):
        return [int(key in self.store.objects) for key in keys]

    def batch_set_v2(self, transfers, extra_info=None):
        for transfer in transfers:
            entry = self.registered_pools[transfer.name]
            keys, _ = self._get_hybrid_page_component_keys(transfer.keys, transfer)
            ptrs, sizes = entry.get_page_buffer_meta(transfer.host_indices)
            parts = [ctypes.string_at(*part) for part in zip(ptrs, sizes)]
            width = len(parts) // len(keys)
            for i, key in enumerate(keys):
                assert key not in self.store.objects, key
                self.store.objects[key] = b"".join(parts[i * width : (i + 1) * width])
        return {}


class LoopStage:
    """A pipeline stage's pool, cut inside a two-cycle loop, and its linker."""

    def __init__(self, store, *, rank, full, window, borrowed):
        mla = dict(
            page_size=PAGE,
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            device="cpu",
            enable_memory_saver=False,
        )
        self.full_layers = [*borrowed, *full]
        self.pool = SWAKVPool(
            size=4 * PAGE,
            size_swa=4 * PAGE,
            page_size=PAGE,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=16,
            swa_attention_layer_ids=window,
            full_attention_layer_ids=self.full_layers,
            borrowed_layer_readers=borrowed,
            device="cpu",
            full_kv_pool_class=DSATokenToKVPool,
            swa_kv_pool_class=MLATokenToKVPool,
            full_kv_pool_kwargs=dict(
                **mla,
                index_head_dim=128,
                kv_cache_dim=16,
                skip_topk_layers=[layer in borrowed for layer in self.full_layers],
            ),
            swa_kv_pool_kwargs=mla,
        )
        for buffers, layers, _ in self._layers():
            for buffer, layer in zip(buffers, layers, strict=True):
                rows = torch.arange(buffer.shape[0]).view(-1, *[1] * (buffer.dim() - 1))
                buffer.copy_(rows % 4 + 4 * layer)
        linker = object.__new__(MooncakeDirectLinker)
        linker.pool_group = resolve_hybrid_device_pool_group(
            kvcache=self.pool,
            page_size=PAGE,
            params=SimpleNamespace(mtp_draft_device_pools=()),
            components={ComponentType.FULL, ComponentType.SWA},
        )
        linker.pools = linker.pool_group.entry_map
        linker.num_layers = linker.pool_group.num_layers
        linker.page_size = PAGE
        linker.pp_rank = rank
        linker.storage = ByteStorage(store, suffix=f"pp{rank}")
        linker.storage.registered_pools = linker.pools
        linker.offload_pools = {n for n, p in linker.pools.items() if p.stored}
        linker.offload_queue, linker.offload_results = Queue(), Queue()
        linker.pending_loads, linker.stats = {}, defaultdict(int)
        linker.gc_frozen = True
        linker.load_layer_group, linker.load_threads = 2, 2
        linker.staging = None
        linker.layer_done_counter = RecordingCounter(linker.num_layers)
        linker.record_transfer_ready = lambda: SimpleNamespace(
            synchronize=lambda: None, synchronize_indices=lambda: None
        )
        self.linker = linker
        self.report = (
            {n: f"pp{rank}" if p.stored else None for n, p in linker.pools.items()},
            linker.pool_group.kv_layer_ids,
        )

    def _layers(self):
        full, swa = self.pool.full_kv_pool, self.pool.swa_kv_pool
        yield full.kv_buffer, self.full_layers, PAGE
        yield full.index_k_with_scale_buffer, self.full_layers, 1
        yield (
            swa.kv_buffer,
            [
                layer
                for layer, (_, window) in self.pool.layers_mapping.items()
                if window
            ],
            PAGE,
        )

    def rows(self, page):
        """Every layer's rows of one page, index keys included."""
        return [
            buffer[page * rows : (page + 1) * rows].clone()
            for buffers, _, rows in self._layers()
            for buffer in buffers
            if buffer.numel()
        ]


class TestLoopPipeline(CustomTestCase):
    """Slots 0-2, then the loop 3-6 run again as 7-10, then 11."""

    def setUp(self):
        super().setUp()
        self.enterContext(get_parallel().override(attn_dcp_size=1))
        self.store = ByteStore()
        cuts = [
            dict(full=[0, 1, 2], window=[], borrowed={}),
            dict(full=[3, 4], window=[], borrowed={}),
            dict(full=[5, 6], window=[7], borrowed={3: 7}),
            dict(full=[], window=[8, 9, 10], borrowed={4: 8, 5: 9, 6: 10}),
            dict(full=[11], window=[], borrowed={}),
        ]
        self.stages = [
            LoopStage(self.store, rank=rank, **cut) for rank, cut in enumerate(cuts)
        ]
        reports = [stage.report for stage in self.stages]

        def all_gather_object(gathered, local, group):
            self.assertIn(local, reports)
            gathered[:] = reports

        params = SimpleNamespace(pp_size=len(cuts), pp_cache_group=None)
        for stage in self.stages:
            linker = stage.linker
            with patch.object(
                torch.distributed, "all_gather_object", all_gather_object
            ):
                linker.pp_stage_suffixes = linker._gather_pp_stage_suffixes(
                    params, stage.report[0]
                )
            linker.load_io_executor = ThreadPoolExecutor(2)
            self.addCleanup(linker.load_io_executor.shutdown)

    def _transfers(self, *, page, keys):
        rows = torch.arange(page * PAGE, (page + len(keys)) * PAGE)
        return [
            PoolTransfer(PoolName.KV, device_indices=rows, keys=keys),
            PoolTransfer(
                PoolName.SWA,
                device_indices=rows[-PAGE:],
                keys=keys[-1:],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            ),
        ]

    def _offload(self, keys):
        for stage in self.stages:
            linker = stage.linker
            self.assertTrue(linker.offload(self._transfers(page=0, keys=keys)))
            linker.offload_queue.put(None)
            linker.offload_thread_func()
            self.assertTrue(linker.pop_completed_offload())

    def test_each_layer_is_stored_once_and_every_stage_restores_its_copies(self):
        self._offload(["a"])
        kv_bytes = sum(
            len(data) for key, data in self.store.objects.items() if key.endswith("_k")
        )
        # Eight full-length layers of 16 bf16 values a row.
        self.assertEqual(kv_bytes, 8 * PAGE * 16 * 2)
        for rank, stage in enumerate(self.stages):
            with self.subTest(stage=rank):
                expected = stage.rows(0)
                for buffers, _, rows in stage._layers():
                    for buffer in buffers:
                        buffer[2 * rows : 3 * rows] = 0
                linker = stage.linker
                self.assertTrue(linker.load("r", self._transfers(page=2, keys=["a"])))
                index = linker.layer_done_counter.update_producer()
                linker.load_layer_wise(index, list(linker.pending_loads.values()))
                self.assertTrue(linker.layer_done_counter.finish(index))
                for loaded, source in zip(stage.rows(2), expected, strict=True):
                    torch.testing.assert_close(loaded, source)

    def test_first_stage_needs_the_window_pages_it_has_no_layer_for(self):
        self._offload(["a"])
        first = self.stages[0].linker
        transfers = self._transfers(page=0, keys=["a"])
        self.assertEqual(first.lookup("r", transfers), [1])
        del self.store.objects["a_pp3_swa"]
        self.assertEqual(first.lookup("r", transfers), [])

    def test_a_borrowed_layer_is_waited_for_with_the_layer_reading_it(self):
        waited = []
        pool = self.stages[3].pool
        pool.register_layer_transfer_counter(SimpleNamespace(wait_until=waited.append))
        for layer in (4, 6, 9):
            pool.layer_router.read(layer)
        pool.get_key_buffer(5)
        self.assertEqual(waited, [0, 2, 1, 1])


if __name__ == "__main__":
    unittest.main()
