"""Unit tests for the compressed MHA host pool (zstd, and rANS after its training pages): pages
must come back byte-exact through the pinned ring and the segment arena under any interleaving
of alloc, write-back, free and load, with compression lagging behind the writes."""

import collections
import random
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from sglang.srt.mem_cache import hicache_kvz_host as kvz
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host import mha_kvz
from sglang.srt.mem_cache.pool_host.kvz_codec import CODEC_RANS
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.mha_kvz import MHATokenToKVPoolZstdHost
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

PAGE_SIZE = 4
LAYER_NUM = 3
HEAD_NUM = 2
HEAD_DIM = 8
DEVICE_PAGES = 96
RING_PAGES = 2 * mha_kvz.WRITE_RESERVE_PAGES
# the longest load a fixed RING_PAGES ring holds beside its write reserve
FITS_TOKENS = (RING_PAGES - mha_kvz.WRITE_RESERVE_PAGES) * PAGE_SIZE


class _Event:
    """Stands in for the write-back / load CUDA event; ``delay=None`` waits for ``set``."""

    def __init__(self, delay=None):
        self._done = threading.Event()
        if delay is not None:
            threading.Timer(delay, self._done.set).start()

    def set(self):
        self._done.set()

    def query(self):
        return self._done.is_set()

    def synchronize(self):
        assert self._done.wait(timeout=60), "event never completed"


def _rows(device_pool, idx):
    k = torch.stack([device_pool.k_buffer[l][idx] for l in range(LAYER_NUM)], 1)
    v = torch.stack([device_pool.v_buffer[l][idx] for l in range(LAYER_NUM)], 1)
    return torch.stack([k, v])


def _cpu_backup(self, device_pool, host_indices, device_indices, io_backend):
    """CPU stand-in for the staged D2H write-back, into ring token ids."""
    self.kv_buffer[:, host_indices] = _rows(device_pool, device_indices)


def _tokens(pages):
    pages = torch.as_tensor(pages, dtype=torch.int64)
    return (pages[:, None] * PAGE_SIZE + torch.arange(PAGE_SIZE)).reshape(-1)


class TestZstdHostPool(CustomTestCase):
    SHARES_GB = (0.002, 0.0123, 0.05)

    def setUp(self):
        self.device_pool = MHATokenToKVPool(
            size=DEVICE_PAGES * PAGE_SIZE,
            page_size=PAGE_SIZE,
            dtype=torch.bfloat16,
            head_num=HEAD_NUM,
            head_dim=HEAD_DIM,
            layer_num=LAYER_NUM,
            device="cpu",
            enable_memory_saver=False,
        )
        self.rng = random.Random(0)
        self.gen = torch.Generator().manual_seed(0)
        self.events = []
        self.event_delay = 0.002
        patches = [
            mock.patch.multiple(
                kvz,
                RING_PAGES=RING_PAGES,
                SEGMENT_BYTES=64,
                THREADS=4,
                DECODE_THREADS=4,
                VERIFY=False,
            ),
            mock.patch.object(mha_kvz, "FILL_CHUNK_PAGES", 8),
            mock.patch.object(
                MHATokenToKVPoolHost, "backup_from_device_all_layer", _cpu_backup
            ),
            mock.patch.object(
                MHATokenToKVPoolZstdHost, "_record_event", lambda _: self._event()
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _event(self):
        if self.event_delay is None:
            self.events.append(_Event())
            return self.events[-1]
        return _Event(self.rng.uniform(0, self.event_delay))

    def _pool(self, ratio=16.0, max_load_tokens=FITS_TOKENS):
        return MHATokenToKVPoolZstdHost(
            buffer_info=self.device_pool.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=ratio,
            host_size=0,
            page_size=PAGE_SIZE,
            layout="page_first",
            pin_memory=False,
            device="cpu",
            device_capacity_tokens=self.device_pool.size,
            start_layer=self.device_pool.start_layer,
            end_layer=self.device_pool.end_layer,
            max_load_tokens=max_load_tokens,
        )

    def _tree(self, pool):
        tree = UnifiedRadixCache.__new__(UnifiedRadixCache)
        tree._kvz_deferred = {}
        tree._kvz_ahead = {}
        tree._kvz_swept = time.monotonic()
        tree.cache_controller = SimpleNamespace(kvz_host=pool)
        tree.tree_core = mock.Mock()
        return tree

    def _fill_device(self, n_pages, kind=None):
        """Device rows 0..n_pages*P get pages of zeros, two-bit noise or random bytes."""
        for page in range(n_pages):
            rows = slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE)
            pick = kind or self.rng.choice(("zeros", "low", "random"))
            for buf in (*self.device_pool.k_buffer, *self.device_pool.v_buffer):
                raw = buf[rows].view(torch.uint8)
                high = {"zeros": 1, "low": 4, "random": 256}[pick]
                raw.copy_(
                    torch.randint(
                        0, high, raw.shape, dtype=torch.uint8, generator=self.gen
                    )
                )

    def _write(self, pool, n_pages, ref, kind=None):
        host = pool.alloc(n_pages * PAGE_SIZE)
        self.assertIsNotNone(host)
        self._fill_device(n_pages, kind)
        dev = torch.arange(n_pages * PAGE_SIZE)
        pool.backup_from_device_all_layer(self.device_pool, host, dev, "direct")
        rows = _rows(self.device_pool, dev)
        for i, page in enumerate(pool._pages(host).tolist()):
            ref[page] = rows[:, i * PAGE_SIZE : (i + 1) * PAGE_SIZE].clone()
        return pool._pages(host).tolist()

    def _load(self, pool, pages):
        """prepare_load + wait_load_ready; the ring tokens and the (unset) load event."""
        host = _tokens(pages)
        if not pool.prepare_load(host):
            return None
        ring = pool.wait_load_ready(host)
        event = _Event()
        pool.loaded(event)
        return ring, event

    def _assert_loaded(self, pool, pages, ring, ref):
        expected = torch.cat([ref[p] for p in pages], 1)
        self.assertTrue(
            torch.equal(
                pool.kv_buffer[:, ring].view(torch.uint8), expected.view(torch.uint8)
            )
        )

    def _drain(self, pool):
        with pool.lock:
            while np.isin(pool.ring_state, (mha_kvz.DIRTY, mha_kvz.FILLING)).any():
                pool._raise_error()
                pool._cv.wait(timeout=0.01)

    def _assert_segments_conserved(self, pool):
        with pool.lock:
            held = pool.page_segs[pool.page_state != mha_kvz.FREE]
            segs = np.concatenate([pool.seg_stack[: pool.seg_top], held[held >= 0]])
            np.testing.assert_array_equal(np.sort(segs), np.arange(pool.n_seg))
            self.assertTrue((pool.page_segs[pool.page_state == mha_kvz.FREE] < 0).all())

    def test_random_interleaving_is_byte_exact(self):
        pool = self._pool()
        ref, inflight = {}, []
        for _ in range(1500):
            op = self.rng.random()
            pinned = {p for pages, _, _ in inflight for p in pages}
            if op < 0.3:
                n = self.rng.randint(1, 80)
                if pool.available_size() >= n * PAGE_SIZE:
                    self._write(pool, n, ref)
            elif op < 0.6:
                free = [p for p in ref if p not in pinned]
                pages = self.rng.sample(free, min(len(free), self.rng.randint(1, 60)))
                if pages:
                    pool.free(_tokens(pages))
                    for p in pages:
                        del ref[p]
            elif op < 0.85 and len(inflight) < 3 and ref:
                pages = self.rng.sample(
                    sorted(ref), min(len(ref), self.rng.randint(1, 64))
                )
                loaded = self._load(pool, pages)
                if loaded is not None:
                    inflight.append((pages, *loaded))
            elif inflight:
                pages, ring, event = inflight.pop(self.rng.randrange(len(inflight)))
                self._assert_loaded(pool, pages, ring, ref)
                event.set()
        for pages, ring, event in inflight:
            self._assert_loaded(pool, pages, ring, ref)
            event.set()
        self._drain(pool)
        self._assert_segments_conserved(pool)
        live = sorted(ref)
        for i in range(0, len(live), 64):
            pages = live[i : i + 64]
            ring, event = self._load(pool, pages)
            self._assert_loaded(pool, pages, ring, ref)
            event.set()
        self._drain(pool)
        self.assertGreater(pool.stats["decompress_pages"], 0)
        self.assertGreater(pool.stats["load_ring_hits"], 0)
        self.assertGreater(pool.stats["ring_evicted_copies"], 0)
        self.assertGreater(pool.stats["raw_pages"], 0)
        self.assertLess(pool.stats["raw_pages"], pool.stats["compress_pages"])
        if kvz.RANS:
            self.assertGreater(pool.stats["rans_pages"], 0)

    def test_free_of_an_in_ring_page(self):
        self.event_delay = None
        pool = self._pool()
        ref = {}
        pages = self._write(pool, 10, ref, kind="low")
        self.assertTrue((pool.page_state[pages] == mha_kvz.IN_RING).all())
        seg_top = pool.seg_top
        pool.free(_tokens(pages[:5]))
        self.assertEqual(pool.seg_top, seg_top)
        self.assertTrue((pool.page_state[pages[:5]] == mha_kvz.FREE).all())
        self.assertTrue(pool.prepare_load(_tokens(pages[5:])))
        for event in self.events:
            event.set()
        ring = pool.wait_load_ready(_tokens(pages[5:]))
        pool.loaded(_Event(0))
        self._assert_loaded(pool, pages[5:], ring, ref)
        self._drain(pool)
        self.assertTrue((pool.page_state[pages[5:]] == mha_kvz.COMPRESSED).all())
        self._assert_segments_conserved(pool)
        for p in pages[:5]:
            del ref[p]
        self.event_delay = 0.0
        again = self._write(pool, 40, ref)
        self._drain(pool)
        ring, event = self._load(pool, again)
        self._assert_loaded(pool, again, ring, ref)

    def test_back_pressure_does_not_deadlock(self):
        self.event_delay = 0.005
        pool = self._pool()
        ref = {}
        held = []
        for n in (
            DEVICE_PAGES,
            DEVICE_PAGES,
            RING_PAGES - mha_kvz.WRITE_RESERVE_PAGES - 2 * DEVICE_PAGES,
        ):
            held += self._write(pool, n, ref, kind="zeros")
        self._drain(pool)
        ring, held_event = self._load(pool, held)
        self.assertEqual(pool.pinned_slots(), len(held))
        writer = threading.Thread(
            target=lambda: [
                self._write(pool, DEVICE_PAGES, ref, kind="low") for _ in range(10)
            ]
        )
        self.event_delay = None
        writer.start()
        deadline = time.monotonic() + 60
        while not pool.stats["write_slot_waits"] and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertGreater(pool.stats["write_slot_waits"], 0)
        while writer.is_alive() and time.monotonic() < deadline:
            for event in list(self.events):
                event.set()
            writer.join(timeout=0.01)
        self.assertFalse(writer.is_alive(), "write-back deadlocked on the ring")
        for event in self.events:
            event.set()
        self._assert_loaded(pool, held, ring, ref)
        self._drain(pool)
        other = [p for p in ref if p not in set(held)][:1]
        self.assertIsNone(self._load(pool, other))
        self.assertEqual(pool.stats["load_refused"], 1)
        self.assertEqual(pool.pinned_slots(), len(held))
        held_event.set()
        ring, event = self._load(pool, other)
        self._assert_loaded(pool, other, ring, ref)
        self.assertEqual(pool.pinned_slots(), 1)
        self.assertTrue(pool.prepare_load(_tokens(held[:8])))
        pool.cancel_load()
        self.assertEqual(pool.pinned_slots(), 1)
        self._assert_segments_conserved(pool)

    def test_prefetch_fills_unpinned_ring_pages(self):
        pool = self._pool()
        ref = {}
        pages = []
        for _ in range(8):
            pages += self._write(pool, DEVICE_PAGES, ref)
        self._drain(pool)
        cold = [p for p in pages if not pool._page_in_ring(np.array([p]))[0]]
        self.assertGreater(len(cold), 100)
        with mock.patch.object(kvz, "PREFETCH_PAGES", 16):
            self.assertFalse(pool.prefetch(np.array(cold[:40])))
            self.assertEqual(pool.stats["prefetch_pages"], 16)
            self._drain(pool)
            self.assertTrue(pool.prefetch(np.array(cold[:16])))
        self.assertEqual(pool.pinned_slots(), 0)
        self.assertTrue(pool.prefetch(np.array(cold[:64])))
        pool.free(_tokens(cold[60:64]))
        for p in cold[60:64]:
            del ref[p]
        self._drain(pool)
        self._assert_segments_conserved(pool)
        hits = pool.stats["load_ring_hits"]
        ring, event = self._load(pool, cold[:60])
        self.assertEqual(pool.stats["load_ring_hits"] - hits, 60)
        self._assert_loaded(pool, cold[:60], ring, ref)

    def test_a_ready_hit_is_evicted_last(self):
        for check in ("load_ready", "prefetch"):
            with self.subTest(check=check):
                pool = self._pool()
                pages = []
                for _ in range(8):
                    pages += self._write(pool, DEVICE_PAGES, {})
                self._drain(pool)
                pages = np.array(pages)
                in_ring = pages[pool._page_in_ring(pages)]
                oldest = in_ring[np.argsort(pool.ring_used[pool.page_ring[in_ring]])][:16]
                self.assertTrue(getattr(pool, check)(oldest))
                # the next write-back takes the least recently used ring pages
                self._write(pool, DEVICE_PAGES, {})
                self.assertTrue(pool._page_in_ring(oldest).all())

    def test_takes_are_the_least_recently_used_across_rankings(self):
        pool = self._pool()
        for _ in range(8):
            self._write(pool, DEVICE_PAGES, {})
        self._drain(pool)
        ok = np.flatnonzero(pool._reusable_mask())
        valid = (pool.ring_state[ok] == mha_kvz.CLEAN) & pool._slot_valid(ok)
        rank = dict(zip(ok.tolist(), np.where(valid, pool.ring_used[ok], -1).tolist()))
        with mock.patch.object(mha_kvz, "VICTIM_PAGES", 8), pool.lock:
            pool._victims_at = len(pool._victims)
            # 5 from one ranking, then 3 more from it and 3 from the next
            got = pool._take_slots(5).tolist()
            pool.ring_state[got] = mha_kvz.FILLING
            got += pool._take_slots(6).tolist()
        self.assertEqual(len(set(got)), 11)
        self.assertLessEqual(max(rank[s] for s in got), sorted(rank.values())[10])

    def test_load_ready_defers_until_the_hit_is_in_the_ring(self):
        pool = self._pool()
        ref = {}
        pages = []
        for _ in range(8):
            pages += self._write(pool, DEVICE_PAGES, ref)
        self._drain(pool)
        cold = [p for p in pages if not pool._page_in_ring(np.array([p]))[0]][:32]
        gate = threading.Event()
        decompress = pool._codec_d.decompress

        def held(*args):
            gate.wait()
            return decompress(*args)

        with mock.patch.object(pool._codec_d, "decompress", held):
            self.assertFalse(pool.load_ready(np.array(cold)))
            self.assertEqual(pool.stats["prefetch_pages"], 32)
            self.assertTrue(
                (pool.ring_state[pool.page_ring[cold]] == mha_kvz.FILLING).all()
            )
            self.assertFalse(pool.load_ready(np.array(cold)))
            self.assertEqual(pool.stats["prefetch_pages"], 32)
            gate.set()
            self._drain(pool)
        self.assertTrue(pool.load_ready(np.array(cold)))
        self.assertEqual(pool.pinned_slots(), 0)
        hits = pool.stats["load_ring_hits"]
        ring, event = self._load(pool, cold)
        self.assertEqual(pool.stats["load_ring_hits"] - hits, 32)
        self._assert_loaded(pool, cold, ring, ref)
        event.set()

    def test_a_load_goes_before_the_rest_of_a_deferred_fill(self):
        pool = self._pool()
        ref, pages = {}, []
        for _ in range(8):
            pages += self._write(pool, DEVICE_PAGES, ref)
        self._drain(pool)
        cold = [p for p in pages if not pool._page_in_ring(np.array([p]))[0]]
        deferred, loaded = cold[:24], cold[24:28]
        entered, gate, batches = threading.Event(), threading.Event(), []
        decompress, jobs = pool._codec_d.decompress, pool._decompress_jobs

        def held(*args):
            entered.set()
            gate.wait()
            return decompress(*args)

        def recorded():
            items = jobs()
            batches.append([int(p) for _, _, job in items for p in job[0]])
            return items

        with (
            mock.patch.object(mha_kvz, "FILL_CHUNK_PAGES", 8),
            mock.patch.object(pool._codec_d, "decompress", held),
            mock.patch.object(pool, "_decompress_jobs", recorded),
        ):
            self.assertFalse(pool.load_ready(np.array(deferred)))
            # the worker decompresses the first 8 deferred pages; 16 wait in the queue
            entered.wait()
            host = _tokens(loaded)
            self.assertTrue(pool.prepare_load(host))
            gate.set()
            ring = pool.wait_load_ready(host)
            event = _Event()
            pool.loaded(event)
            self._drain(pool)
        self.assertEqual(batches[0][:4], loaded)
        self.assertEqual(sorted(p for b in batches for p in b), sorted(deferred[8:] + loaded))
        self._assert_loaded(pool, loaded, ring, ref)
        event.set()

    def test_deferred_admission_counts_ready_and_timeout(self):
        host = mock.Mock(lock=threading.Lock(), stats=collections.Counter(), fills_done=0)
        tree = self._tree(host)
        tree.tree_core.build_load_back_spec.return_value = (mock.Mock(), None)
        host.pages_of.return_value = np.arange(4)
        req = mock.Mock(rid="r", host_hit_length=64, best_match_node=5)
        host.load_ready.return_value = False
        with mock.patch.object(kvz, "DEFER_MS", 10_000):
            self.assertFalse(tree.kvz_load_ready(req))
            # no decompression batch landed since: held without looking at the pages
            self.assertFalse(tree.kvz_load_ready(req))
            self.assertEqual(host.load_ready.call_count, 1)
            host.fills_done = 1
            host.load_ready.return_value = True
            self.assertTrue(tree.kvz_load_ready(req))
        # the hit's pages are looked up once while the request waits, again when it is ready
        self.assertEqual(tree.tree_core.build_load_back_spec.call_count, 2)
        self.assertEqual(host.stats["gate_stale"], 0)
        self.assertEqual((host.stats["defer_reqs"], host.stats["defer_rounds"]), (1, 2))
        self.assertEqual(host.stats["defer_ready"], 1)
        self.assertEqual(tree._kvz_deferred, {})
        host.load_ready.return_value = False
        with mock.patch.object(kvz, "DEFER_MS", 0):
            self.assertTrue(tree.kvz_load_ready(req))
        self.assertEqual(host.stats["defer_reqs"], 2)
        self.assertEqual(host.stats["defer_timeouts"], 1)
        self.assertEqual(tree._kvz_deferred, {})
        req.host_hit_length = 0
        self.assertTrue(tree.kvz_load_ready(req))
        self.assertEqual(host.load_ready.call_count, 3)
        self.assertEqual(host.record_defer.call_count, 2)

    def test_gate_wait_is_bounded_and_ends_when_the_fill_lands(self):
        pool = self._pool()
        ref, pages = {}, []
        for _ in range(8):
            pages += self._write(pool, DEVICE_PAGES, ref)
        self._drain(pool)
        cold = np.array([p for p in pages if not pool._page_in_ring(np.array([p]))[0]][:16])
        gate = threading.Event()
        decompress = pool._codec_d.decompress

        def held(*args):
            gate.wait()
            return decompress(*args)

        with mock.patch.object(pool._codec_d, "decompress", held):
            self.assertFalse(pool.load_ready(cold))
            t0 = time.monotonic()
            self.assertFalse(pool.wait_filled(cold, t0 + 0.02))
            self.assertGreaterEqual(time.monotonic() - t0, 0.02)
            threading.Timer(0.01, gate.set).start()
            self.assertTrue(pool.wait_filled(cold, time.monotonic() + 10))
        self.assertEqual((pool.stats["gate_waits"], pool.stats["gate_wait_ready"]), (2, 1))
        self.assertEqual(pool.sched_calls["hidden_wait"], 2)
        self.assertGreaterEqual(pool.sched_ns["hidden_wait"], 20e6)
        own = pool.sched_top_ns - pool.sched_stock_ns - pool.sched_ns["hidden_wait"]
        line = pool._sched_line()
        self.assertAlmostEqual(
            float(line.split(" ms of it kvz")[0].split(", ")[-1]), own / 1e6, delta=0.1
        )
        self._drain(pool)

    def test_gate_waits_only_while_the_pass_allows_it(self):
        host = mock.Mock(lock=threading.Lock(), stats=collections.Counter(), fills_done=0)
        tree = self._tree(host)
        tree.tree_core.build_load_back_spec.return_value = (mock.Mock(), None)
        host.pages_of.return_value = np.arange(4)
        req = mock.Mock(rid="r", host_hit_length=64, best_match_node=5)
        host.load_ready.return_value = False
        host.wait_filled.return_value = False
        with mock.patch.object(kvz, "DEFER_MS", 10_000):
            self.assertFalse(tree.kvz_load_ready(req))
            host.wait_filled.assert_not_called()
            # held, and no fill landed: the pages are checked again only because it may wait
            tree.kvz_wait_until = time.monotonic() + 10
            host.wait_filled.return_value = True
            self.assertTrue(tree.kvz_load_ready(req))
            self.assertEqual(host.load_ready.call_count, 2)
            host.wait_filled.assert_called_once()
            self.assertEqual(host.stats["defer_ready"], 1)
            # a hit that the wait makes ready is never deferred
            self.assertTrue(tree.kvz_load_ready(mock.Mock(rid="s", host_hit_length=64, best_match_node=6)))
        self.assertEqual(host.stats["defer_reqs"], 1)
        self.assertEqual(tree._kvz_deferred, {})

    def test_the_gate_may_wait_only_behind_a_long_extend_on_the_gpu(self):
        from sglang.srt.managers.scheduler import Scheduler

        def until(overlap=True, extend=True, tokens=16384):
            batch = SimpleNamespace(
                forward_mode=SimpleNamespace(is_extend=lambda: extend),
                extend_num_tokens=tokens,
            )
            sched = SimpleNamespace(enable_overlap=overlap, last_batch=batch)
            return Scheduler._kvz_gate_wait_until(sched)

        t0 = time.monotonic()
        self.assertGreater(until(), t0 + 0.02)
        self.assertLess(until(), time.monotonic() + kvz.GATE_WAIT_MS / 1e3 + 1e-3)
        self.assertEqual(until(overlap=False), 0.0)
        self.assertEqual(until(extend=False), 0.0)
        self.assertEqual(until(tokens=kvz.GATE_WAIT_TOKENS - 1), 0.0)
        self.assertEqual(until(tokens=None), 0.0)
        with mock.patch.object(kvz, "GATE_WAIT_MS", 0):
            self.assertEqual(until(), 0.0)
        sched = SimpleNamespace(enable_overlap=True, last_batch=None)
        self.assertEqual(Scheduler._kvz_gate_wait_until(sched), 0.0)

    def test_prefetch_ahead_once_per_hit(self):
        host = mock.Mock(stats=collections.Counter(), fills_done=0)
        tree = self._tree(host)
        tree.tree_core.build_load_back_spec.return_value = (mock.Mock(), None)
        host.pages_of.return_value = np.arange(4)
        reqs = [
            mock.Mock(rid=str(i), host_hit_length=64 * (i % 4 != 1), best_match_node=i)
            for i in range(8)
        ]
        stale = {"2"}
        matched = lambda r: r.rid not in stale
        with mock.patch.object(kvz, "AHEAD", 3):
            tree.kvz_prefetch_ahead(reqs, matched)
            # request 1 has no host hit and 2 was not matched this pass
            self.assertEqual(sorted(tree._kvz_ahead), ["0", "3", "4"])
            self.assertEqual(host.prefetch.call_count, 3)
            tree.kvz_prefetch_ahead(reqs, matched)
            self.assertEqual(host.prefetch.call_count, 3)
            reqs[3].best_match_node = 30
            stale.clear()
            tree.kvz_prefetch_ahead(reqs, matched)
            self.assertEqual(sorted(tree._kvz_ahead), ["0", "2", "3", "4"])
            self.assertEqual(host.prefetch.call_count, 5)
            with mock.patch.object(kvz, "AHEAD", 0):
                tree.kvz_prefetch_ahead(reqs[5:], matched)
            self.assertEqual(host.prefetch.call_count, 5)
        # the gate checks a prefetched hit's pages, and before admitting looks the span up again
        host.load_ready.return_value = True
        calls = tree.tree_core.build_load_back_spec.call_count
        self.assertTrue(tree.kvz_load_ready(reqs[0]))
        self.assertEqual(tree.tree_core.build_load_back_spec.call_count, calls + 1)
        self.assertEqual(host.load_ready.call_count, 1)
        self.assertNotIn("0", tree._kvz_ahead)
        # the anchor's host span grew since the prefetch: the gate judges the new span
        host.pages_of.return_value = np.arange(6)
        host.load_ready.side_effect = lambda pages: len(pages) == 4
        self.assertFalse(tree.kvz_load_ready(reqs[3]))
        self.assertEqual(host.stats["gate_stale"], 1)
        self.assertEqual(len(host.load_ready.call_args[0][0]), 6)

    def test_prefetch_on_arrival_leaves_the_request_unmatched(self):
        host = mock.Mock(stats=collections.Counter(), fills_done=0)
        tree = self._tree(host)
        tree.tree_core.build_load_back_spec.return_value = (mock.Mock(), None)
        host.pages_of.return_value = np.arange(4)
        req = SimpleNamespace(rid="r", origin_input_ids=[1, 2], output_ids=[3])
        tree._match_tree = mock.Mock(
            return_value=SimpleNamespace(host_hit_length=64, best_match_node=7)
        )
        with mock.patch(
            "sglang.srt.mem_cache.unified_radix_cache._req_radix_key"
        ) as key:
            tree.kvz_prefetch_arrival(req)
            key.assert_called_once_with(tree, req, [1, 2, 3])
            self.assertIsNone(tree._match_tree.call_args[0][0].req)
            host.prefetch.assert_called_once()
            self.assertEqual(tree._kvz_ahead["r"][0], 7)
            self.assertEqual(vars(req).keys(), {"rid", "origin_input_ids", "output_ids"})
            tree._match_tree.return_value = SimpleNamespace(
                host_hit_length=0, best_match_node=8
            )
            tree.kvz_prefetch_arrival(SimpleNamespace(rid="s", origin_input_ids=[1], output_ids=[]))
            self.assertEqual(host.prefetch.call_count, 1)
            self.assertNotIn("s", tree._kvz_ahead)

    def test_a_write_back_is_one_job_while_the_ring_has_room(self):
        pool = self._pool()
        self._write(pool, DEVICE_PAGES, {})
        self.assertEqual(pool.stats["write_jobs"], 1)
        self.assertEqual(pool.sched_calls["write"], 1)
        self.assertGreater(pool.sched_top_ns, 0)
        self._drain(pool)
        self.assertEqual(pool.ring_evt.max(), 0)
        self.assertEqual(pool._events, {})

    def test_the_longest_load_fits_the_ring(self):
        # w12a: a host hit longer than ring - reserve pages was refused at every admission,
        # and as the shortest prefill it blocked the waiting queue for good.
        longest = RING_PAGES
        pool = self._pool(max_load_tokens=longest * PAGE_SIZE)
        self.assertEqual(pool.ring_pages, longest + mha_kvz.WRITE_RESERVE_PAGES)
        ref, pages = {}, []
        while len(pages) < longest:
            pages += self._write(pool, min(DEVICE_PAGES, longest - len(pages)), ref)
        self._drain(pool)
        loaded = self._load(pool, pages)
        self.assertIsNotNone(loaded)
        self._assert_loaded(pool, pages, loaded[0], ref)
        loaded[1].set()
        fixed = self._pool()
        self.assertEqual(fixed.ring_pages, RING_PAGES)
        over = []
        while len(over) <= RING_PAGES - mha_kvz.WRITE_RESERVE_PAGES:
            over += self._write(fixed, DEVICE_PAGES, {})
        with self.assertRaisesRegex(RuntimeError, "does not fit"):
            fixed.prepare_load(_tokens(over))
        with self.assertRaisesRegex(ValueError, "context-length"):
            self._pool(max_load_tokens=None)

    def test_admission_gate_cost_per_round_is_bounded(self):
        """300 waiting requests of 1,400 host-hit pages each: the scheduler thread's kvz work
        per round (the gate, for DEFER_PER_ROUND deferred and up to 2 admitted requests, as
        the scheduler calls it) stays under 1 ms whatever the queue length."""
        hit, n_req = 1400, 300
        self.event_delay = 0.0
        pool = self._pool(ratio=48.0, max_load_tokens=2 * hit * PAGE_SIZE)
        ref, pages = {}, []
        while len(pages) < 4000:
            pages += self._write(pool, DEVICE_PAGES, ref, kind="low")
        self._drain(pool)
        rng = np.random.default_rng(0)
        toks = [_tokens(rng.choice(pages, hit, replace=False)) for _ in range(n_req)]
        tree = self._tree(pool)
        tree.tree_core.build_load_back_spec.side_effect = lambda node: (
            SimpleNamespace(host_indices=toks[node]),
            None,
        )
        waiting = [
            SimpleNamespace(
                rid=str(i), host_hit_length=hit * PAGE_SIZE, best_match_node=i
            )
            for i in range(n_req)
        ]
        per_round = []
        with (
            mock.patch.object(mha_kvz, "FILL_CHUNK_PAGES", 128),
            mock.patch.object(kvz, "DEFER_MS", 50),
        ):
            while waiting and len(per_round) < 5000:
                cpu, wall, admitted, deferred = 0.0, 0.0, set(), 0
                for req in waiting:
                    c0, t0 = time.thread_time(), time.perf_counter()
                    ready = tree.kvz_load_ready(req)
                    cpu += time.thread_time() - c0
                    wall += time.perf_counter() - t0
                    if ready:
                        admitted.add(req.rid)
                        if len(admitted) == 2:
                            break
                    else:
                        deferred += 1
                        if deferred >= kvz.DEFER_PER_ROUND:
                            break
                per_round.append((cpu, wall))
                waiting = [r for r in waiting if r.rid not in admitted]
                time.sleep(0.002)
        self.assertEqual(waiting, [])
        cpu_ms, wall_ms = (np.array(per_round) * 1e3).T
        print(
            f"gate per round over {len(per_round)} rounds: scheduler-thread CPU p50 "
            f"{np.percentile(cpu_ms, 50):.3f} p99 {np.percentile(cpu_ms, 99):.3f} max "
            f"{cpu_ms.max():.3f} ms, wall p50 {np.percentile(wall_ms, 50):.3f} p99 "
            f"{np.percentile(wall_ms, 99):.3f} max {wall_ms.max():.3f} ms; deferred "
            f"{pool.stats['defer_reqs']} ready {pool.stats['defer_ready']} timed out "
            f"{pool.stats['defer_timeouts']}"
        )
        # wall time also counts the thread being descheduled or waiting for the GIL, which
        # follows the node's load, not the gate's work
        self.assertLess(np.percentile(cpu_ms, 99), 1.0)

    def test_sized_pool_fits_its_share(self):
        token_bytes = 2 * LAYER_NUM * HEAD_NUM * HEAD_DIM * 2
        index_bytes = 13
        meta_bytes = kvz.segments_per_page(PAGE_SIZE * token_bytes) * 4
        meta_bytes += kvz.PAGE_META_BYTES
        for share_gb in self.SHARES_GB:
            host_gb = kvz.size_host_tier(
                kv_share_gb=share_gb,
                kv_bytes_per_token=token_bytes,
                index_bytes_per_token=index_bytes,
                page_size=PAGE_SIZE,
                max_load_tokens=FITS_TOKENS,
            )
            pool = MHATokenToKVPoolZstdHost(
                buffer_info=self.device_pool.get_device_pool_infos()[0].buffer_info,
                host_to_device_ratio=1.0,
                host_size=host_gb,
                page_size=PAGE_SIZE,
                layout="page_first",
                pin_memory=False,
                device="cpu",
                device_capacity_tokens=self.device_pool.size,
                start_layer=self.device_pool.start_layer,
                end_layer=self.device_pool.end_layer,
                max_load_tokens=FITS_TOKENS,
            )
            side = pool.physical_bytes() + pool.page_num * PAGE_SIZE * index_bytes
            self.assertLessEqual(side, share_gb * 1e9)
            page_cost = (
                PAGE_SIZE * (token_bytes / kvz.RATIO_CAP + index_bytes) + meta_bytes
            )
            self.assertGreater(side, share_gb * 1e9 - 4 * page_cost)

    def _coded_pages(self, pool, ref, n):
        """n compressed pages of two-bit noise."""
        pages = self._write(pool, n, ref, kind="low")
        self._drain(pool)
        return pages

    def test_verify_flags_a_corrupted_page(self):
        with mock.patch.object(kvz, "VERIFY", True):
            pool = self._pool()
        ref = {}
        pages = self._coded_pages(pool, ref, 4)
        with pool.lock:
            pool.page_ring[pages] = -1
            pool.arena[pool.page_segs[pages[2], 0] * pool.seg_bytes + 7] ^= 0xFF
        self.assertTrue(pool.prepare_load(_tokens(pages)))
        # A flipped byte either breaks the zstd frame / rANS lane or decodes to wrong bytes.
        with self.assertRaisesRegex(
            RuntimeError,
            r"failed on (1 pages, CRC mismatch on 0|0 pages, CRC mismatch on 1)",
        ):
            pool.wait_load_ready(_tokens(pages))


class TestRansHostPool(TestZstdHostPool):
    """The same with SGLANG_HICACHE_KVZ_HOST=rans: the first TRAIN pages are stored as zstd
    while their bytes train the tables, later ones as rANS (or raw)."""

    TRAIN = 32
    # the tables alone take 3.5 MB at this geometry
    SHARES_GB = (0.01, 0.0123, 0.05)

    def setUp(self):
        super().setUp()
        for p in (
            mock.patch.multiple(kvz, RANS=True, RANS_TRAIN_PAGES=self.TRAIN),
            mock.patch.object(mha_kvz, "RANS_FILL_GROUP", 2),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _coded_pages(self, pool, ref, n):
        self._write(pool, self.TRAIN, ref, kind="low")
        self._drain(pool)
        pages = super()._coded_pages(pool, ref, n)
        self.assertTrue((pool.page_codec[pages] == CODEC_RANS).all())
        return pages


if __name__ == "__main__":
    unittest.main()
