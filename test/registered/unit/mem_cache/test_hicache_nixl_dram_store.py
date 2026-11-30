"""CPU tests for the nixl_dram HiCache backend -- no service, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import ctypes
import importlib.util
import itertools
import os
import threading
import time
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import EnvBool, envs
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.storage.nixl_dram.nixl_dram_client import (
    ERR_XFER,
    NixlDramClient,
    NixlDramConfig,
    NixlDramError,
    NixlTransport,
)
from sglang.srt.mem_cache.storage.nixl_dram.nixl_dram_store import HiCacheNixlDram
from sglang.test.test_utils import CustomTestCase


def _store(*, client=None, **extra):
    config = HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=3,
        pp_size=8,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=True,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="org/model",
        extra_config={
            "nixl_dram_registry_dir": "/unused",
            "nixl_dram_expected_services": 1,
            "nixl_dram_reg_chunk_mib": 2048,
            **extra,
        },
    )
    if client is None:
        client = mock.Mock()
        client.register_buffer.return_value = 0
    return HiCacheNixlDram(config, client=client)


class TestNixlDramPoolRegistration(CustomTestCase):
    def test_mamba_pool_with_a_list_kv_buffer_registers_every_state_buffer(self):
        # MambaPoolHost.kv_buffer is the list of its state buffers (temporal, conv...).
        temporal = torch.zeros((8, 3, 1, 4, 4), dtype=torch.float32)
        conv = torch.zeros((8, 3, 1, 2, 4), dtype=torch.float32)
        pool = SimpleNamespace(
            page_size=1,
            kv_buffer=[temporal, conv],
            get_hybrid_pool_buffer=lambda: [temporal, conv],
        )
        store = _store()
        store.register_mem_host_pool_v2(pool, PoolName.MAMBA)

        units = store.store.set_page_units.call_args.args[0]
        self.assertEqual(
            units,
            {
                temporal.data_ptr(): temporal.stride(0) * temporal.element_size(),
                conv.data_ptr(): conv.stride(0) * conv.element_size(),
            },
        )
        registered = [c.args for c in store.store.register_buffer.call_args_list]
        self.assertEqual(
            registered,
            [
                (temporal.data_ptr(), temporal.numel() * temporal.element_size()),
                (conv.data_ptr(), conv.numel() * conv.element_size()),
            ],
        )
        self.assertIs(store.registered_pools[PoolName.MAMBA], pool)

    def test_pp_keys_carry_the_stage(self):
        store = _store()
        self.assertEqual(store.mla_suffix, "3")
        self.assertEqual(store.mha_suffix, "0_3")

    def test_write_ledger_context_is_scoped_to_the_physical_write(self):
        store = _store()
        context = {"reason": "state_tombstone", "op_id": 42, "pp_rank": 0, "tp_rank": 0}
        with store.write_ledger_context(context):
            store._put_batch_zero_copy_impl(["state"], [100], [256])
        store.store.batch_put_from.assert_called_once_with(
            ["state"], [100], [256], ledger_context=context
        )
        store.store.batch_put_from.reset_mock()
        store._put_batch_zero_copy_impl(["other"], [200], [64])
        store.store.batch_put_from.assert_called_once_with(["other"], [200], [64])

    def test_v6_timeout_exits_without_releasing_active_dma_handle(self):
        class Exited(BaseException):
            pass

        names = (
            "SGLANG_HICACHE_L3_WRITE_STATE_ON_TOMBSTONE",
            "SGLANG_HICACHE_L3_READ_WITHIN_TREE_KV",
        )
        for enabled in names:
            transport = NixlTransport.__new__(NixlTransport)
            transport.agent = mock.Mock()
            flags = dict.fromkeys(names, "0")
            flags[enabled] = "1"
            with (
                self.subTest(flag=enabled),
                mock.patch.dict(os.environ, flags),
                mock.patch(
                    "sglang.srt.mem_cache.storage.nixl_dram.nixl_dram_client.time.monotonic",
                    return_value=2,
                ),
                mock.patch(
                    "sglang.srt.mem_cache.storage.nixl_dram.nixl_dram_client.os._exit",
                    side_effect=Exited,
                ) as exit_process,
            ):
                with self.assertRaises(Exited):
                    transport.wait(["active-handle", "PROC"], deadline=1)
                exit_process.assert_called_once_with(86)
                transport.agent.release_xfer_handle.assert_not_called()

    def test_v6_terminal_error_releases_handle_and_disabled_timeout_is_unchanged(self):
        flags = {
            "SGLANG_HICACHE_L3_WRITE_STATE_ON_TOMBSTONE": "0",
            "SGLANG_HICACHE_L3_READ_WITHIN_TREE_KV": "0",
        }
        transport = NixlTransport.__new__(NixlTransport)
        transport.agent = mock.Mock()
        with mock.patch.dict(os.environ, flags):
            self.assertEqual(transport.wait(["h", "PROC"], deadline=-1), "TIMEOUT")
        transport.agent.release_xfer_handle.assert_called_once_with("h")
        transport.agent.reset_mock()
        flags["SGLANG_HICACHE_L3_READ_WITHIN_TREE_KV"] = "1"
        with mock.patch.dict(os.environ, flags):
            self.assertEqual(transport.wait(["h", "ERR"], deadline=-1), "ERR")
        transport.agent.release_xfer_handle.assert_called_once_with("h")


class _MemTransport:
    """In-memory stand-in for NIXL: like ShmTransport, it refuses local ranges that were not registered."""

    def __init__(self, pool_bytes):
        self.pool = (ctypes.c_char * pool_bytes)()
        self.base = ctypes.addressof(self.pool)
        self.local, self.posts = [], []
        self.memmove = ctypes.memmove  # bound now, so tests can patch the staging copies' memmove alone

    def register_local(self, ranges):
        self.local.extend((p, p + n) for p, n in ranges)

    def post(self, op, remote, local, remote_descs):
        self.posts.append((op, list(local)))
        for (la, n, _), (ra, _, _) in zip(local, remote_descs):
            la, n, ra = int(la), int(n), int(ra)
            if not any(s <= la and la + n <= e for s, e in self.local):
                raise NixlDramError(f"local range 0x{la:x}+{n} is not registered")
            dst, src = (self.base + ra, la) if op == "WRITE" else (la, self.base + ra)
            self.memmove(dst, src, n)

    def wait(self, posted, deadline):
        return "DONE"

    def close(self):
        pass


def _staged_client(staging_mib, pool_bytes=1 << 20):
    client = NixlDramClient.__new__(NixlDramClient)
    client.cfg = SimpleNamespace(xfer_timeout_s=5.0)
    client.transport = _MemTransport(pool_bytes)
    client.remotes, client.service_names = [None], ["svc0"]
    client.counters = {"xfer_errors": 0}
    client._lock = threading.Lock()
    client._staging = None
    client._init_staging(staging_mib)
    return client


def _host(n, fill):
    b = (ctypes.c_char * n)(*([fill] * n))
    return b, ctypes.addressof(b)


class TestNixlDramStaging(CustomTestCase):
    def test_write_and_read_bounce_through_staging_with_an_unregistered_host_pool(self):
        client = _staged_client(1)
        a, pa = _host(3000, 7)
        b, pb = _host(5000, 9)
        plans = {0: [(0, 0), (1, 8192)]}
        ptrs, sizes = [[pa], [pb]], [[3000], [5000]]
        self.assertEqual(client._transfer("WRITE", plans, ptrs, sizes), {0: "DONE"})
        _, stage, cap = client._staging
        for op, local in client.transport.posts:
            self.assertTrue(all(stage <= la and la + n <= stage + cap for la, n, _ in local))
        ctypes.memset(pa, 0, 3000)
        ctypes.memset(pb, 0, 5000)
        self.assertEqual(client._transfer("READ", plans, ptrs, sizes), {0: "DONE"})
        self.assertEqual(bytes(a), bytes([7]) * 3000)
        self.assertEqual(bytes(b), bytes([9]) * 5000)

    def test_multi_part_object_is_packed_contiguously(self):
        client = _staged_client(1)
        a, pa = _host(100, 1)
        b, pb = _host(200, 2)
        self.assertEqual(client._transfer("WRITE", {0: [(0, 0)]}, [[pa, pb]], [[100, 200]]), {0: "DONE"})
        self.assertEqual(client.transport.pool[0:300], bytes([1]) * 100 + bytes([2]) * 200)

    def test_batch_larger_than_staging_is_sent_in_chunks(self):
        client = _staged_client(1, pool_bytes=2 << 20)
        objs = [_host(400 << 10, k + 1) for k in range(3)]  # 3 x 400 KiB through 1 MiB of staging
        plans = {0: [(k, k * (400 << 10)) for k in range(3)]}
        state = client._transfer("WRITE", plans, [[p] for _, p in objs], [[400 << 10]] * 3)
        self.assertEqual(state, {0: "DONE"})
        self.assertEqual(len(client.transport.posts), 2)
        for k in range(3):
            off = k * (400 << 10)
            self.assertEqual(client.transport.pool[off : off + 16], bytes([k + 1]) * 16)

    def test_object_larger_than_staging_fails_its_service(self):
        client = _staged_client(1, pool_bytes=4 << 20)
        big, pbig = _host(2 << 20, 3)
        self.assertEqual(client._transfer("WRITE", {0: [(0, 0)]}, [[pbig]], [[2 << 20]]), {0: "ERR"})

    def test_without_staging_the_host_pointers_are_posted_directly(self):
        client = _staged_client(0)
        a, pa = _host(64, 5)
        client.transport.register_local([(pa, 64)])
        self.assertEqual(client._transfer("WRITE", {0: [(0, 0)]}, [[pa]], [[64]]), {0: "DONE"})
        self.assertEqual(client.transport.posts[0][1][0][0], pa)

    def test_parts_inside_a_registered_host_buffer_move_as_torch_rows_both_ways(self):
        client = _staged_client(1, pool_bytes=1 << 20)
        page = 4096
        pool, pp = _host(64 * page, 0)  # a host pool buffer of 64 pages, two "pools" of rows inside it
        idx_pool, ip = _host(64 * 512, 0)
        client.register_buffer(pp, 64 * page)
        client.register_buffer(ip, 64 * 512)
        pages = [5, 9, 40]
        for k, pg in enumerate(pages):
            ctypes.memset(pp + pg * page, 10 + k, page)
            ctypes.memset(ip + pg * 512, 20 + k, 512)
        ptrs = [[pp + pg * page, ip + pg * 512] for pg in pages]
        sizes = [[page, 512]] * 3
        plans = {0: [(k, k * (page + 512)) for k in range(3)]}
        with mock.patch("ctypes.memmove", side_effect=AssertionError("row-aligned parts must not use memmove")):
            self.assertEqual(client._transfer("WRITE", plans, ptrs, sizes), {0: "DONE"})
        for k in range(3):
            off = k * (page + 512)
            self.assertEqual(client.transport.pool[off : off + page], bytes([10 + k]) * page)
            self.assertEqual(client.transport.pool[off + page : off + page + 512], bytes([20 + k]) * 512)
        ctypes.memset(pp, 0, 64 * page)
        ctypes.memset(ip, 0, 64 * 512)
        self.assertEqual(client._transfer("READ", plans, ptrs, sizes), {0: "DONE"})
        for k, pg in enumerate(pages):
            self.assertEqual(bytes(pool[pg * page : (pg + 1) * page]), bytes([10 + k]) * page)
            self.assertEqual(bytes(idx_pool[pg * 512 : (pg + 1) * 512]), bytes([20 + k]) * 512)
        self.assertEqual(bytes(pool[0:page]), bytes(page))  # untouched rows stay untouched

    def test_failed_read_service_does_not_overwrite_host_rows(self):
        client = _staged_client(1)
        a, pa = _host(256, 0)
        client.register_buffer(pa, 256)
        client.transport.wait = lambda posted, deadline: "ERR"
        self.assertEqual(client._transfer("READ", {0: [(0, 0)]}, [[pa]], [[256]]), {0: "ERR"})
        self.assertEqual(bytes(a), bytes(256))

    def test_register_buffer_skips_the_host_pool_in_staging_mode(self):
        client = _staged_client(1)
        before = list(client.transport.local)
        host, ph = _host(4096, 1)
        self.assertEqual(client.register_buffer(ph, 4096), 0)
        self.assertEqual(client.transport.local, before)
        self.assertEqual(len(client._host_views), 1)


class _RewritePool:
    page_size = 1

    def __init__(self, parts=1):
        self.kv_buffer = torch.full((3, parts, 16), 9, dtype=torch.uint8)
        self.conv_buffer = [None] * (parts - 1)

    def get_page_buffer_meta(self, indices):
        rows = [part for i in indices.tolist() for part in self.kv_buffer[i]]
        return [row.data_ptr() for row in rows], [row.numel() for row in rows]


class _IndexRpc:
    """Only replace RPC transport; alloc/exists/commit run the real L3 index."""

    def __init__(self, index):
        self.index = index
        self.calls = []

    def call_many(self, requests):
        replies = {}
        for service, (request, _) in requests.items():
            self.calls.append(request)
            op, keys = request["op"], request["keys"]
            if op == "exists":
                reply = {"present": self.index.exists(keys)}
            elif op == "alloc":
                reply = {
                    "addrs": self.index.alloc(
                        keys,
                        request["sizes"],
                        request["token"],
                        request["lease_s"],
                        ledger_context=request.get("ledger_context"),
                    )
                }
            elif op == "commit":
                reply = {
                    "done": self.index.commit(
                        request["token"],
                        keys,
                        request["ok"],
                        ledger_context=request.get("ledger_context"),
                    )
                }
            else:
                raise AssertionError(f"Unexpected RPC: {op}")
            replies[service] = (reply, None)
        return replies, {}


class _OriginalNixlStore(HiCacheNixlDram):
    # The served methods before this switch, sharing the very same fake client
    # and host pools as the new backend. Do not emulate the old pre-filter.
    batch_set_v1 = MooncakeStore.batch_set_v1
    batch_set_v2 = MooncakeStore.batch_set_v2
    _batch_exist = MooncakeStore._batch_exist


class TestNixlDramRewriteRefresh(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[4] / "scripts/aria-l3/nixl_dram_l3.py"
        spec = importlib.util.spec_from_file_location("rewrite_l3_helper", path)
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        cls.SlabIndex = helper.SlabIndex

    def _backend(self, enabled):
        clock = mock.Mock(return_value=10.0)
        client = _staged_client(0, pool_bytes=8192)
        client.cfg = NixlDramConfig(lease_s=60, xfer_timeout_s=1)
        client.page_units = {}
        client.name, client.services = "cpu-test", [None]
        client._seq = itertools.count()
        client._first = {"put": True}
        client._timing, client._timing_logged = {}, time.monotonic()
        client.counters = defaultdict(int)
        index = self.SlabIndex(0, 8192, 4096, align=16, clock=clock)
        client.rpc = _IndexRpc(index)
        with envs.SGLANG_HICACHE_L3_REFRESH_ON_REWRITE.override(enabled):
            store = _store(client=client)
        return store, index, clock

    def _seed(self, store, index, keys, sizes, token="seed"):
        addrs = index.alloc(keys, sizes, token, lease_s=60)
        self.assertTrue(all(addr >= 0 for addr in addrs))
        for addr, size in zip(addrs, sizes):
            ctypes.memset(store.store.transport.base + addr, 7, size)
        self.assertEqual(
            index.commit(token, keys, [True] * len(keys)), [True] * len(keys)
        )

    @staticmethod
    def _object_bytes(store, index, key):
        entry = index.entries[key]
        addr = index.addr(entry)
        return bytes(store.store.transport.pool[addr : addr + entry.size])

    def _pools(self, store):
        # Packed KV, scalar indexer, and separate KDA temporal + conv objects.
        pools = {
            PoolName.KV: _RewritePool(parts=2),
            PoolName.INDEXER: _RewritePool(),
            PoolName.MAMBA: _RewritePool(parts=3),
        }
        store.mem_pool_host = pools[PoolName.KV]
        store.registered_pools = pools
        for pool in pools.values():
            buf = pool.kv_buffer
            store.store.register_buffer(buf.data_ptr(), buf.numel())
        return pools

    def test_default_off_and_boot_log_on_nonzero_ranks(self):
        flag = envs.SGLANG_HICACHE_L3_REFRESH_ON_REWRITE
        self.assertIsInstance(flag, EnvBool)
        with mock.patch.dict(os.environ):
            os.environ.pop(flag.name, None)
            self.assertIs(flag.get(), False)
        for enabled in (False, True):
            config = _store().storage_config
            config.tp_rank, config.tp_size = 2, 4
            with (
                self.subTest(enabled=enabled),
                flag.override(enabled),
                self.assertLogs(
                    "sglang.srt.mem_cache.storage.nixl_dram.nixl_dram_store",
                    level="INFO",
                ) as logs,
            ):
                HiCacheNixlDram(config, client=mock.Mock())
            self.assertEqual(len(logs.output), 1)
            self.assertIn("tp_rank 2 pp_rank 3/8", logs.output[0])
            self.assertIn(f"{flag.name}={'on' if enabled else 'off'}", logs.output[0])

    def test_off_has_identical_store_calls_and_results_to_original(self):
        for version in (1, 2):
            for keys in (["stored"], ["stored", "missing", "failed"]):
                with (
                    self.subTest(version=version, keys=keys),
                    envs.SGLANG_HICACHE_L3_REFRESH_ON_REWRITE.override(False),
                ):
                    store = _store()
                    self._pools(store)
                    client = store.store
                    client.batch_is_exist.side_effect = lambda ks: [
                        int("stored" in k) for k in ks
                    ]
                    client.batch_put_from.side_effect = lambda ks, *args: [
                        ERR_XFER if "failed" in k else 0 for k in ks
                    ]
                    original = _OriginalNixlStore.__new__(_OriginalNixlStore)
                    original.__dict__.update(store.__dict__)
                    indices = torch.arange(len(keys))
                    transfers = [
                        PoolTransfer(name=name, keys=keys, host_indices=indices)
                        for name in store.registered_pools
                    ]
                    observed = []
                    for backend in (original, store):
                        client.reset_mock()
                        result = (
                            backend.batch_set_v1(keys, indices)
                            if version == 1
                            else backend.batch_set_v2(transfers)
                        )
                        observed.append((result, list(client.mock_calls)))
                    self.assertEqual(observed[0], observed[1])
                    expected = ["failed" != key for key in keys]
                    self.assertEqual(
                        result,
                        expected
                        if version == 1
                        else dict.fromkeys(store.registered_pools, expected),
                    )
                    self.assertEqual(client.batch_is_exist.call_count, 1)

    def test_stored_rewrite_refreshes_real_lru_without_transfer(self):
        for version in (1, 2):
            with self.subTest(version=version):
                store, index, clock = self._backend(True)
                self._pools(store)
                key = "org-model_stored_3_k"
                self._seed(store, index, [key], [32])
                clock.return_value = 20.0
                self._seed(store, index, ["newer"], [32], token="newer")
                entry = index.entries[key]
                self.assertEqual(list(index.classes[32].lru), [key, "newer"])
                before = bytes(store.store.transport.pool)
                clock.return_value = 100.0
                with mock.patch.object(
                    store, "_batch_postprocess", wraps=store._batch_postprocess
                ) as postprocess:
                    if version == 1:
                        result = store.batch_set_v1(["stored"], torch.tensor([0]))
                    else:
                        result = store.batch_set_v2(
                            [
                                PoolTransfer(
                                    name=PoolName.KV,
                                    keys=["stored"],
                                    host_indices=torch.tensor([0]),
                                )
                            ]
                        )[PoolName.KV]
                self.assertEqual(result, [True])
                self.assertEqual(postprocess.call_args.args[0], [0])
                self.assertIs(index.entries[key], entry)
                self.assertEqual(entry.last, 100.0)
                self.assertEqual(list(index.classes[32].lru), ["newer", key])
                self.assertEqual(store.store.transport.posts, [])
                self.assertEqual(bytes(store.store.transport.pool), before)
                self.assertEqual([r["op"] for r in store.store.rpc.calls], ["alloc"])
                self.assertEqual(index.stats["exists_hits"], 1)
                self.assertEqual(index.stats["puts"], 2)  # seeded objects only
                self.assertEqual(store.store.counters["put_bytes"], 0)
                self.assertEqual(store.store.counters["put_skipped"], 1)

    def test_mixed_pools_preserve_missing_writes_commits_and_per_key_results(self):
        for fail_write in (False, True):
            with self.subTest(fail_write=fail_write):
                observed = []
                # Reuse the same host pointers so the exact transfer descriptors
                # and commit requests can be compared with the off path.
                pools = None
                for enabled in (False, True):
                    store, index, clock = self._backend(enabled)
                    if pools is None:
                        pools = self._pools(store)
                    else:
                        store.mem_pool_host = pools[PoolName.KV]
                        store.registered_pools = pools
                        for pool in pools.values():
                            buf = pool.kv_buffer
                            store.store.register_buffer(buf.data_ptr(), buf.numel())
                    transfers = [
                        PoolTransfer(
                            name=name,
                            keys=["stored", "missing"],
                            host_indices=torch.tensor([0, 1]),
                        )
                        for name in pools
                    ]
                    keys, sizes = [], []
                    for transfer in transfers:
                        components, _ = store._get_hybrid_page_component_keys(
                            transfer.keys, transfer
                        )
                        keys.extend(store._tag_keys(components))
                        sizes.extend(
                            [32 if transfer.name == PoolName.KV else 16]
                            * len(components)
                        )
                    # Also pre-store just the temporal object of the second KDA
                    # page: its two missing conv objects must still be written.
                    stored = [
                        k for k in keys if "stored" in k or k.endswith("_temporal")
                    ]
                    missing = [k for k in keys if k not in stored]
                    self._seed(
                        store, index, stored, [sizes[keys.index(k)] for k in stored]
                    )
                    stored_bytes = {
                        k: self._object_bytes(store, index, k) for k in stored
                    }
                    clock.return_value = 100.0
                    if fail_write:
                        store.store.transport.wait = lambda posted, deadline: "ERR"
                    with mock.patch.object(
                        store, "_batch_postprocess", wraps=store._batch_postprocess
                    ) as postprocess:
                        result = store.batch_set_v2(transfers)
                    raw_results = [call.args[0] for call in postprocess.call_args_list]
                    calls = store.store.rpc.calls
                    self.assertEqual(
                        [r["op"] for r in calls],
                        ["alloc", "commit"]
                        if enabled
                        else ["exists", "alloc", "commit"],
                    )
                    alloc = next(r for r in calls if r["op"] == "alloc")
                    self.assertEqual(alloc["keys"], keys if enabled else missing)
                    commit = next(r for r in calls if r["op"] == "commit")
                    self.assertEqual(commit["keys"], missing)
                    self.assertEqual(commit["ok"], [not fail_write] * len(missing))
                    for k in stored:
                        entry = index.entries[k]
                        self.assertEqual(entry.last, 100.0 if enabled else 10.0)
                        self.assertEqual(
                            self._object_bytes(store, index, k), stored_bytes[k]
                        )
                    for k in missing:
                        self.assertEqual(k in index.entries, not fail_write)
                        if not fail_write:
                            entry = index.entries[k]
                            self.assertTrue(entry.committed)
                            self.assertEqual(
                                self._object_bytes(store, index, k),
                                bytes([9]) * entry.size,
                            )
                    expected = dict.fromkeys(pools, [True, not fail_write])
                    self.assertEqual(result, expected)
                    self.assertEqual(
                        index.stats["exists_hits"], len(stored) if enabled else 0
                    )
                    observed.append(
                        (result, raw_results, store.store.transport.posts, commit)
                    )
                self.assertEqual(observed[0], observed[1])

    def test_queries_are_real_during_and_after_a_failed_put(self):
        for version in (1, 2):
            with self.subTest(version=version):
                store, index, clock = self._backend(True)
                self._pools(store)
                key = "org-model_stored_3_k"
                self._seed(store, index, [key], [32])
                clock.return_value = 100.0
                queried = []

                def failed_put(*args, **kwargs):
                    reader = threading.Thread(
                        target=lambda: queried.append(
                            store._batch_exist([key, "absent"])
                        )
                    )
                    reader.start()
                    reader.join()
                    raise RuntimeError("injected put failure")

                with (
                    mock.patch.object(
                        store, "_put_batch_zero_copy_impl", side_effect=failed_put
                    ),
                    self.assertRaisesRegex(RuntimeError, "injected put failure"),
                ):
                    if version == 1:
                        store.batch_set_v1(["stored"], torch.tensor([0]))
                    else:
                        store.batch_set_v2(
                            [
                                PoolTransfer(
                                    name=PoolName.KV,
                                    keys=["stored"],
                                    host_indices=torch.tensor([0]),
                                )
                            ]
                        )
                self.assertEqual(queried, [[1, 0]])
                self.assertEqual(store._batch_exist([key, "absent"]), [1, 0])
                self.assertEqual(index.entries[key].last, 10.0)


if __name__ == "__main__":
    unittest.main()
