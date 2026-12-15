"""dtier thread split: the scheduler thread only reads the tree and hands each
tier copy to the backup thread with one queue put; the backup thread builds,
writes and acks the copy, fits the tier slice and accounts host evictions."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import os
import threading
import time
import unittest
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.mem_cache import dtier as D
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.test_utils import CustomTestCase

PS = 2
_TIER = ("_issue", "_ack", "_fit", "_drop", "_account", "_mru", "log")


class _Pool:
    def __init__(self, size, spt, page_size):
        self.size, self.size_per_token, self.page_size = size, spt, page_size
        self.dtier_gen = None

    def available_size(self):
        return 0  # near full: every walk trigger fires

    def free(self, idx):
        self.dtier_gen[idx] += 1


class _Backend:
    def dtier_object_keys(self, kvh, kvp, sth, stp):
        pools = kvp if kvh else stp
        return [f"{h}_{s}" for h in kvh or sth for s in ["o", *(p.value for p in pools)]]


class TestDTierOffPath(CustomTestCase):
    def setUp(self):
        env = {"SGLANG_DTIER_BYTES": "6000", "SGLANG_DTIER_AHEAD_TOKENS": "16",
               "SGLANG_DTIER_STATE_AHEAD_FRAC": "0.25", "SGLANG_DTIER_LOG_S": "1e9"}
        with patch.dict(os.environ, env):
            self._build()

    def _build(self):
        self.kv, ind, self.mam = _Pool(256, 100, PS), _Pool(256, 10, PS), _Pool(8, 5000, 1)
        group = NS(entry_map={PoolName.KV: NS(host_pool=self.kv),
                              PoolName.INDEXER: NS(host_pool=ind),
                              PoolName.MAMBA: NS(host_pool=self.mam)})
        cc = object.__new__(HybridCacheController)
        cc.mem_pool_host, cc.storage_backend, cc.page_size = group, _Backend(), PS
        cc.storage_stop_event = threading.Event()
        cc.backup_queue, cc.ack_backup_queue = Queue(), Queue()
        cc._dtier_backup = self._io
        self.cc = cc
        self.nodes = {}  # node id -> (hashes, host slots, mamba slot or None)
        self.cands, self.mcands, self.chains, self.evict_log = [], [], {}, []
        tc = NS(
            build_storage_backup_spec=self._spec,
            host_eviction_candidates_cascade=lambda n, m: list(self.cands),
            mamba_host_eviction_candidates=lambda m: list(self.mcands),
            dtier_state_kv_chain=lambda nid, m: self.chains.get(nid, [nid]),
            set_dtier_evict_log=lambda on: self.evict_log.clear(),
            take_dtier_evict_log=lambda: [self.evict_log.pop(0) for _ in list(self.evict_log)],
        )
        cache = NS(cache_controller=cc, tree_core=tc, page_size=PS, tp_world_size=1,
                   sidecar_pool_specs=[SidecarPoolSpec(PoolName.INDEXER, PoolName.KV)],
                   _residency=None)
        cache._build_sidecar_transfers = lambda phase, kx, comp: (
            UnifiedRadixCache._build_sidecar_transfers(cache, phase, kx, comp)
        )
        self.dt = D.DTier(cache)
        self.calls = []  # (tier method, thread id)
        for name in _TIER:
            fn = getattr(self.dt, name)
            setattr(self.dt, name, self._recorded(name, fn))
        self.free_mid_copy = ()
        self.io_threads = []

    def _recorded(self, name, fn):
        def call(*a, **k):
            self.calls.append((name, threading.get_ident()))
            return fn(*a, **k)

        return call

    def _spec(self, nid, _p):
        hs, host, slot = self.nodes[nid]
        comp = {}
        if slot is not None:
            comp[ComponentType.MAMBA] = [PoolTransfer(
                name=PoolName.MAMBA, host_indices=torch.tensor([slot]), keys=[hs[-1]],
                hit_policy=PoolHitPolicy.TRAILING_PAGES)]
        return NS(hash_value=hs, host_value=torch.tensor(host, dtype=torch.int64), comp_xfers=comp)

    def _io(self, op):
        """The store I/O: removes and puts succeed; listed slots are freed mid-copy."""
        self.io_threads.append(threading.get_ident())
        self.kv.free(torch.tensor(self.free_mid_copy, dtype=torch.int64))
        op.dtier_remove_rc = [0] * len(op.dtier_remove_keys or [])
        op.dtier_kv_ok = [True] * len(op.hash_value)
        op.dtier_state_ok = PoolName.MAMBA in [t.name for t in op.pool_transfers or []]
        op.dtier_done_gen = op.dtier_gen_probe()
        op.dtier_io_s = 0.001

    def _node(self, nid, hashes, slot=None):
        base = 4 * nid
        self.nodes[nid] = (hashes, list(range(base, base + PS * len(hashes))), slot)
        return (nid, PS * len(hashes), slot is not None, hashes[-1])

    def _run_backup_thread(self):
        """Run the controller's real backup loop until every handed copy ran."""
        t = threading.Thread(target=self.cc.backup_thread_func, daemon=True)
        t.start()
        deadline = time.monotonic() + 10
        while (self.dt.handed or not self.cc.backup_queue.empty()) and time.monotonic() < deadline:
            time.sleep(0.005)
        self.cc.storage_stop_event.set()
        self.cc.backup_queue.put(None)
        t.join(5)
        self.cc.storage_stop_event.clear()
        return t.ident

    def test_scheduler_hands_off_and_backup_thread_owns_the_tier(self):
        dt, main = self.dt, threading.get_ident()
        self.cands[:] = [self._node(1, ["a1", "a2"], slot=0), self._node(2, ["b1"])]
        dt.before_evict()
        # Scheduler side: tree reads and hand-offs only, no tier work.
        self.assertEqual(self.calls, [])
        ops = list(self.cc.backup_queue.queue)
        self.assertEqual([o.dtier_node for o in ops], [1, 2])
        self.assertTrue(all(o.dtier and o.pool_transfers is None for o in ops))
        self.assertEqual(ops[0].dtier_slot_gen[0].tolist(), [0, 0])
        self.assertEqual(ops[0].dtier_state_xfer.host_indices.tolist(), [0])
        self.assertEqual(dt.handed, {1, 2})
        dt._walk_full()  # handed, not run yet: not handed again
        self.assertEqual(self.cc.backup_queue.qsize(), 2)

        bt = self._run_backup_thread()
        self.assertTrue(self.calls and all(tid == bt for _, tid in self.calls))
        self.assertEqual(set(self.io_threads), {bt})
        self.assertEqual(dt.index, {"a1": D.KV, "a2": D.KV | D.STATE, "b1": D.KV})
        self.assertEqual(dt.used, 3 * 220 + 5000)
        self.assertFalse(dt.inflight_kv or dt.inflight_state or dt.handed or dt.writing)
        self.assertTrue(self.cc.ack_backup_queue.empty())  # no ack reaches the scheduler
        issued = [o for o in ops if o.pool_transfers]
        self.assertEqual(issued[0].pool_transfers[0].name, PoolName.MAMBA)
        self.assertIn(PoolName.INDEXER, [t.name for t in issued[0].pool_transfers])
        self.assertEqual(issued[0].dtier_wb_rows[0].tolist(), [4, 6])

        # Host evictions: the scheduler hands the log over; the tier accounts it.
        self.calls.clear()
        self.cands[:] = []
        self.evict_log += [(2, 2, 0, ["b1"]), (3, 2, 0, ["c1"])]
        dt.after_evict()
        dt.on_read(["a1"])
        self.assertEqual(self.calls, [])
        self.assertEqual(dt.st["victim_tok"], 0)
        self._run_backup_thread()
        self.assertEqual((dt.st["victim_tok"], dt.st["saved_tok"], dt.st["lost_tok"]), (4, 2, 2))
        self.assertEqual(list(dt.index)[-1], "a1")
        self.assertTrue(all(tid != main for _, tid in self.calls))
        dt.log()

    def test_torn_copy_is_dead_before_it_leaves_in_flight(self):
        dt = self.dt
        seen = []

        class Dead(dict):
            def __setitem__(s, h, t):
                seen.append(h in dt.inflight_kv or h in dt.inflight_state)
                super().__setitem__(h, t)

        dt.dead_at = Dead()
        self.cands[:] = [self._node(5, ["e1"])]
        dt._walk_full()
        self.free_mid_copy = (20,)
        self._run_backup_thread()
        self.assertEqual(seen, [True])
        self.assertNotIn("e1", dt.index)
        self.assertEqual(dt.st["dropped_pages"], 1)
        read = NS(start_time=0.0, hash_value=["e1"])
        self.assertTrue(dt.read_suspect(read))

    def test_fit_queues_removes_in_one_key_build(self):
        dt = self.dt
        for i in range(5):
            self.cands[:] = [self._node(10 + i, [f"p{i}"])]
            dt._walk_full()
            self._run_backup_thread()
        built = []
        keys = dt.cc.storage_backend.dtier_object_keys
        dt.cc.storage_backend.dtier_object_keys = lambda *a: (built.append(a), keys(*a))[1]
        dt.writing = dt.cap - dt.used + 4 * 220  # four pages over the slice
        dt._fit()
        self.assertEqual(len(built), 1)
        self.assertEqual(dt.st["tier_evicted_pages"], 4)
        hs = built[0][0]
        self.assertEqual(dt.removes, [f"{h}_{s}" for h in hs for s in ("o", "indexer")])
        self.assertEqual(dt.rm_info[f"{hs[0]}_indexer"], (110, hs[0]))

    def test_flush_drops_copies_not_run_yet(self):
        dt = self.dt
        self.cands[:] = [self._node(30, ["u1"])]
        dt.on_order_change()  # urgent hand-off
        self.assertEqual(len(self.cc.dtier_urgent), 1)
        dt.reset()
        self.assertFalse(self.cc.dtier_urgent or dt.handed)
        self.cc.backup_queue.queue.clear()  # as the controller's reset does
        self._run_backup_thread()
        self.assertNotIn("u1", dt.index)


class TestMooncakeDTierKeys(CustomTestCase):
    def test_a_page_keys_are_adjacent(self):
        store = object.__new__(MooncakeStore)
        store.config_prefix, store.is_mla_backend, store.mla_suffix = "P", True, "r0"
        store.mem_pool_host = NS(kv_buffer=object())
        store._get_hybrid_page_component_keys = lambda keys, t: (
            [f"{k}_{t.name}_{i}" for k in keys for i in range(2)], 2)
        got = store.dtier_object_keys(["h1", "h2"], [PoolName.INDEXER], [], [PoolName.MAMBA])
        self.assertEqual(got, ["P_h1_r0_k", "P_h1_indexer_0", "P_h1_indexer_1",
                               "P_h2_r0_k", "P_h2_indexer_0", "P_h2_indexer_1"])
        got = store.dtier_object_keys([], [PoolName.INDEXER], ["s1", "s2"], [PoolName.MAMBA])
        self.assertEqual(got, ["P_s1_mamba_0", "P_s1_mamba_1", "P_s2_mamba_0", "P_s2_mamba_1"])


if __name__ == "__main__":
    unittest.main()
