"""Unit tests for host-pool allocation and free-list bookkeeping."""

import contextlib
import threading
import unittest
import unittest.mock
from functools import partial
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.device_pool_info import MambaStateBufferInfo
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.memory_pool import (
    MambaPool,
    MHATokenToKOnlyPool,
    MHATokenToKVPool,
    MHATokenToKVPoolFP4,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.memory_pool_host import (
    DeepSeekV4PagedHostPool,
    LogicalHostPool,
)
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry, base
from sglang.srt.mem_cache.pool_host import mamba as mamba_pool_host
from sglang.srt.mem_cache.pool_host.dsa import (
    DSAIndexerPoolHost,
    make_dsa_indexer_pool_decl,
)
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKOnlyPoolHost,
    MHATokenToKVPoolHost,
    get_mha_host_pool_cls,
)
from sglang.srt.mem_cache.pool_host.mla import MLAHostAllocation, MLATokenToKVPoolHost
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestHostKVCache(CustomTestCase):
    def setUp(self):
        self.page_size = 2
        # Small device pool is enough to construct the host pool.
        self.device_pool = MHATokenToKVPool(
            size=self.page_size * 2,
            page_size=self.page_size,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        self.host_pool = MHATokenToKVPoolHost(
            buffer_info=self.device_pool.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=self.page_size,
            layout="layer_first",
            pin_memory=False,
            device="cpu",
            allocator_type="default",
            device_capacity_tokens=self.device_pool.size
            if self.device_pool.host_capacity_tokens is None
            else self.device_pool.host_capacity_tokens,
            start_layer=self.device_pool.start_layer,
            end_layer=self.device_pool.end_layer,
            write_back_staging=self.device_pool.hicache_write_back_staging,
        )

    def test_info_host_does_not_retain_owner_or_rebuild_pointer_tables(self):
        """Host construction preserves physical allocations without retaining pools."""
        import gc
        import weakref

        pool = MHATokenToKVPool(
            size=16,
            page_size=2,
            dtype=torch.float16,
            head_num=1,
            head_dim=4,
            layer_num=2,
            start_layer=7,
            end_layer=9,
            device="cpu",
            enable_memory_saver=False,
        )
        info = pool.get_device_pool_infos()[0]
        self.assertEqual(info.layer_ids, (7, 8))
        pointer_table = pool.k_data_ptrs
        owner = weakref.ref(pool)
        del pool
        gc.collect()
        self.assertIsNone(owner())
        host = MHATokenToKVPoolHost(
            info.buffer_info,
            2,
            0,
            2,
            "layer_first",
            pin_memory=False,
            device_capacity_tokens=8,
            start_layer=7,
            end_layer=9,
        )
        self.addCleanup(host.destroy)
        self.assertIs(host.device_k_data_ptrs, pointer_table)
        self.assertEqual(host.size, 18)
        self.assertIs(host.device_k_buffers[0], info.buffer_info.buffers.k[0])
        self.assertNotIn("device_pool", vars(host))
        self.assertNotIn("mtp_draft_device_pools", vars(host))

    def test_mha_model_layer_ids_follow_hybrid_and_empty_stage(self):
        """Hybrid compact buffer positions must not become model layer IDs."""
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        for layers in ([7, 12], []):
            root = HybridLinearKVPool(
                size=8,
                page_size=2,
                dtype=torch.float16,
                head_num=1,
                head_dim=4,
                full_attention_layer_ids=layers,
                device="cpu",
                mamba_pool=None,
            )
            info = root.full_kv_pool.get_device_pool_infos()[0]
            self.assertEqual(info.layer_ids, tuple(layers))
            info.buffer_info.validate(layer_ids=info.layer_ids)
            self.assertEqual(len(info.buffer_info.buffers.k), len(layers))

    def test_direct_page_first_direct_rejects_strided_rows(self):
        device = self.device_pool
        device.k_buffer = [
            torch.empty((buf.shape[0] * 2, *buf.shape[1:]), dtype=buf.dtype)[::2]
            for buf in device.k_buffer
        ]
        device.v_buffer = [
            torch.empty((buf.shape[0] * 2, *buf.shape[1:]), dtype=buf.dtype)[::2]
            for buf in device.v_buffer
        ]
        device._init_data_ptrs_and_strides()
        host = MHATokenToKVPoolHost(
            buffer_info=device.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=self.page_size,
            layout="page_first_direct",
            pin_memory=False,
            device="cpu",
            allocator_type="default",
            device_capacity_tokens=device.size,
            start_layer=device.start_layer,
            end_layer=device.end_layer,
        )
        self.addCleanup(host.destroy)
        src = torch.tensor([0, 1])
        host_slots = host.alloc(len(src))
        with self.assertRaisesRegex(NotImplementedError, "direct_lf_pf"):
            host.backup_from_device_all_layer(device, host_slots, src, "direct")
        with self.assertRaisesRegex(NotImplementedError, "direct_pf_lf"):
            host.load_to_device_per_layer(device, host_slots, src, 0, "direct")

    def test_packed_transfers_use_captured_target_and_draft_buffers(self):
        """Target and draft rows retain their bound destinations during transfer."""

        def copy_rows(*, src_layers, dst_layers, src_indices, dst_indices, page_size):
            for src, dst in zip(src_layers, dst_layers, strict=True):
                dst[dst_indices] = src[src_indices]

        for mla in (False, True):
            with self.subTest(mla=mla):
                pool_type = MLATokenToKVPool if mla else MHATokenToKVPool
                host_type = MLATokenToKVPoolHost if mla else MHATokenToKVPoolHost
                geometry = (
                    dict(kv_lora_rank=2, qk_rope_head_dim=2)
                    if mla
                    else dict(head_num=1, head_dim=4)
                )
                pools = tuple(
                    pool_type(
                        size=4,
                        page_size=2,
                        dtype=torch.float16,
                        layer_num=layers,
                        device="cpu",
                        enable_memory_saver=False,
                        **geometry,
                    )
                    for layers in (2, 1, 1)
                )
                host_inputs = dict(
                    device_capacity_tokens=pools[0].size,
                    start_layer=pools[0].start_layer,
                    end_layer=pools[0].end_layer,
                    draft_buffer_infos=tuple(
                        pool.get_device_pool_infos()[0].buffer_info
                        for pool in pools[1:]
                    ),
                )
                if mla:
                    host_inputs["target_layer_num"] = pools[0].layer_num
                host = host_type(
                    pools[0].get_device_pool_infos()[0].buffer_info,
                    host_to_device_ratio=2,
                    host_size=0,
                    page_size=2,
                    layout="layer_first",
                    pin_memory=False,
                    **host_inputs,
                )
                self.addCleanup(host.destroy)
                names = ("kv_buffer",) if mla else ("k_buffer", "v_buffer")
                buffers = [
                    buffer
                    for name in names
                    for pool in pools
                    for buffer in getattr(pool, name)
                ]
                for value, buffer in enumerate(buffers, 1):
                    buffer.fill_(value)
                source = torch.tensor([2, 3])
                saved = [buffer[source].clone() for buffer in buffers]
                destination = torch.tensor([4, 5])
                host_indices = torch.tensor([0, 1])
                module = "mla" if mla else "mha"
                with unittest.mock.patch(
                    f"sglang.srt.mem_cache.pool_host.{module}.transfer_kv_direct",
                    side_effect=copy_rows,
                    create=True,
                ):
                    with contextlib.ExitStack() as patches:
                        for pool in pools:
                            for name in names:
                                patches.enter_context(
                                    unittest.mock.patch.object(pool, name, None)
                                )
                        host.backup_from_device_all_layer(
                            pools[0], host_indices, source, "direct"
                        )
                        for buffer in buffers:
                            buffer.zero_()
                        for layer in range(4):
                            pool = pools[0] if layer < 2 else pools[layer - 1]
                            host.load_to_device_per_layer(
                                pool,
                                host_indices,
                                destination,
                                layer,
                                "direct",
                                is_draft=layer >= 2,
                            )
                for buffer, expected in zip(buffers, saved, strict=True):
                    torch.testing.assert_close(buffer[destination], expected)
                    self.assertEqual(torch.count_nonzero(buffer[:4]).item(), 0)

    def test_index_k_host_pool_joins_a_host_pool_group(self):
        """Grouping a main KV pool with a K-only index pool raised AttributeError."""
        index_pool = MHATokenToKOnlyPool(
            size=self.page_size * 2,
            page_size=self.page_size,
            dtype=torch.float16,
            head_num=1,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        index_host = MHATokenToKOnlyPoolHost(
            index_pool, self.host_pool, "layer_first", pin_memory=False
        )
        group = HostPoolGroup(
            [
                PoolEntry(
                    name=PoolName.KV,
                    host_pool=self.host_pool,
                    device_pool=self.device_pool,
                    layer_mapper=lambda layer_id: layer_id,
                    is_primary_index_anchor=True,
                ),
                PoolEntry(
                    name=PoolName.INDEXER,
                    host_pool=index_host,
                    device_pool=index_pool,
                    layer_mapper=lambda layer_id: layer_id,
                ),
            ]
        )
        self.assertFalse(group.can_use_write_back_jit)

    def test_reject_packed_scaled_kv_before_host_allocation(self):
        """Packed target or draft KV previously lost scales and used wrong row bytes."""
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            FP4MXBlock16KVCacheMethod,
            NVFP4KVCacheMethod,
        )

        for pool_cls, method in (
            (MHATokenToKVPool, FP4MXBlock16KVCacheMethod()),
            (
                MHATokenToKVPool,
                NVFP4KVCacheMethod(
                    num_layers=1, device="cpu", native_scale_layout=False
                ),
            ),
            (MHATokenToKVPoolFP4, None),
        ):
            pool = pool_cls(
                size=32,
                page_size=16,
                dtype=torch.bfloat16,
                head_num=2,
                head_dim=64,
                layer_num=1,
                device="cpu",
                enable_memory_saver=False,
                enable_alt_stream=False,
                quant_method=method,
            )
            for target, drafts in ((pool, ()), (self.device_pool, (pool,))):
                with self.subTest(
                    pool=type(pool).__name__, method=method, draft=bool(drafts)
                ):
                    with unittest.mock.patch.object(
                        base.HostKVCache,
                        "__init__",
                        side_effect=AssertionError(
                            "unsupported format reached allocation"
                        ),
                    ):
                        with self.assertRaisesRegex(
                            ValueError, "KV scale layout 'token'"
                        ):
                            MHATokenToKVPoolHost(
                                buffer_info=target.get_device_pool_infos()[
                                    0
                                ].buffer_info,
                                host_to_device_ratio=2,
                                host_size=0,
                                page_size=16,
                                layout="layer_first",
                                pin_memory=False,
                                draft_buffer_infos=tuple(
                                    pool.get_device_pool_infos()[0].buffer_info
                                    for pool in drafts
                                ),
                                device_capacity_tokens=target.size
                                if target.host_capacity_tokens is None
                                else target.host_capacity_tokens,
                                start_layer=target.start_layer,
                                end_layer=target.end_layer,
                                write_back_staging=target.hicache_write_back_staging,
                            )

    def test_unscaled_fp8_and_asymmetric_host_capacity(self):
        """The FP4 guard must not reject byte-backed FP8 or asymmetric rows."""
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            CPUFP8KVCacheMethod,
        )

        for dtype, method, v_head_dim in (
            (torch.float8_e4m3fn, None, 64),
            (torch.bfloat16, CPUFP8KVCacheMethod(), 64),
            (torch.bfloat16, None, 32),
        ):
            with self.subTest(dtype=dtype, method=method, v_head_dim=v_head_dim):
                pool = MHATokenToKVPool(
                    size=32,
                    page_size=16,
                    dtype=dtype,
                    head_num=2,
                    head_dim=64,
                    v_head_dim=v_head_dim,
                    layer_num=1,
                    device="cpu",
                    enable_memory_saver=False,
                    enable_alt_stream=False,
                    quant_method=method,
                )
                host = get_mha_host_pool_cls(
                    pool.get_device_pool_infos()[0].buffer_info
                )(
                    buffer_info=pool.get_device_pool_infos()[0].buffer_info,
                    device_capacity_tokens=pool.size,
                    start_layer=pool.start_layer,
                    end_layer=pool.end_layer,
                    host_to_device_ratio=2,
                    host_size=0,
                    page_size=16,
                    layout="page_first",
                    pin_memory=False,
                )
                self.addCleanup(host.destroy)
                expected_bytes = sum(
                    buf.numel() * buf.element_size()
                    for buf in (*pool.k_buffer, *pool.v_buffer)
                ) // (pool.size + pool.page_size)
                self.assertEqual(host.get_size_per_token(), expected_bytes)

    def test_multiple_attention_rows_per_token(self):
        for rows_per_token in (1, 3):
            device_pool = MHATokenToKVPool(
                size=4,
                page_size=self.page_size,
                dtype=torch.float16,
                head_num=2 * rows_per_token,
                head_dim=4,
                layer_num=2,
                device="cpu",
                enable_memory_saver=False,
            )
            # Report logical heads while retaining the wider physical rows.
            device_pool.head_num = 2
            for layout in (
                "layer_first",
                "page_first",
                "page_first_direct",
                "page_head",
            ):
                with self.subTest(rows_per_token=rows_per_token, layout=layout):
                    host_pool = MHATokenToKVPoolHost(
                        buffer_info=device_pool.get_device_pool_infos()[0].buffer_info,
                        host_to_device_ratio=2.0,
                        host_size=0,
                        page_size=self.page_size,
                        layout=layout,
                        pin_memory=False,
                        device_capacity_tokens=device_pool.size
                        if device_pool.host_capacity_tokens is None
                        else device_pool.host_capacity_tokens,
                        start_layer=device_pool.start_layer,
                        end_layer=device_pool.end_layer,
                        write_back_staging=device_pool.hicache_write_back_staging,
                    )
                    device_row = device_pool.k_buffer[0][0]
                    row_bytes = device_row.numel() * device_row.element_size()
                    self.assertEqual(host_pool.element_dim, device_row.numel())
                    self.assertEqual(host_pool.token_stride_size, row_bytes)
                    self.assertEqual(
                        host_pool.size_per_token, 2 * device_pool.layer_num * row_bytes
                    )
                    self.assertEqual(
                        host_pool.kv_buffer.nbytes,
                        host_pool.size * host_pool.size_per_token,
                    )

    def test_double_alloc(self):
        indices = self.host_pool.alloc(4)
        self.assertEqual(len(indices), 4)
        # Mimic bookkeeping corruption: push an already-used slot back to the
        # head of free_slots so the next alloc would hand out an in-use slot.
        leak = torch.tensor([int(indices[0])])
        self.host_pool.free_slots = torch.cat([leak, self.host_pool.free_slots])
        with self.assertRaises(AssertionError) as ctx:
            self.host_pool.alloc(4)
        msg = str(ctx.exception)
        self.assertIn("Double-alloc", msg)
        self.assertIn(f"[{int(leak[0])}]", msg)

    def test_double_free(self):
        indices = self.host_pool.alloc(4)
        self.assertEqual(len(indices), 4)
        self.host_pool.free(indices[:2])
        # indices[1] is double freed.
        with self.assertRaises(AssertionError) as ctx:
            self.host_pool.free(indices[1:])
        msg = str(ctx.exception)
        self.assertIn("Double-free", msg)
        self.assertIn(f"[{int(indices[1])}]", msg)

    def test_free_unallocated(self):
        indices = torch.tensor([1])
        with self.assertRaises(AssertionError) as ctx:
            self.host_pool.free(indices)
        msg = str(ctx.exception)
        self.assertIn("Double-free", msg)
        self.assertIn(f"[{int(indices[0])}]", msg)

    def test_free_after_clear(self):
        indices = self.host_pool.alloc(4)
        self.host_pool.clear()
        with self.assertRaises(AssertionError) as ctx:
            self.host_pool.free(indices)
        msg = str(ctx.exception)
        self.assertIn("Double-free", msg)
        self.assertIn(str(indices.tolist()), msg)

    def test_shm_allocator(self):
        shm_host_pool = MHATokenToKVPoolHost(
            buffer_info=self.device_pool.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=self.page_size,
            layout="layer_first",
            pin_memory=False,
            device="cpu",
            allocator_type="shm",
            device_capacity_tokens=self.device_pool.size
            if self.device_pool.host_capacity_tokens is None
            else self.device_pool.host_capacity_tokens,
            start_layer=self.device_pool.start_layer,
            end_layer=self.device_pool.end_layer,
            write_back_staging=self.device_pool.hicache_write_back_staging,
        )
        self.assertIsNotNone(shm_host_pool.fd)
        self.assertGreaterEqual(shm_host_pool.fd, 0)

        indices = shm_host_pool.alloc(4)
        self.assertEqual(len(indices), 4)
        shm_host_pool.free(indices)

    def test_empty_free_keeps_release_list_empty(self):
        self.assertEqual(self.host_pool.free(torch.empty(0, dtype=torch.int64)), 0)
        self.assertEqual(self.host_pool.num_release_slots, 0)
        self.assertEqual(self.host_pool.release_slots, [])


class TestLazyHostPoolRelease(CustomTestCase):
    @staticmethod
    def _make_mamba_pool():
        pool = MambaPoolHost.__new__(MambaPoolHost)
        pool.size = 8
        pool.page_size = 1
        pool.device = "cpu"
        pool.lock = threading.RLock()
        pool.clear()
        return pool

    @staticmethod
    def _make_deepseek_v4_pool():
        pool = DeepSeekV4PagedHostPool.__new__(DeepSeekV4PagedHostPool)
        pool.size = 8
        pool.slot_page_size = 2
        pool.lock = threading.RLock()
        pool.clear()
        return pool

    @staticmethod
    def _make_logical_pool():
        return LogicalHostPool(size=8, page_size=2)

    @staticmethod
    def _make_transfer_pool(*, page_aligned_only):
        pool = DeepSeekV4PagedHostPool.__new__(DeepSeekV4PagedHostPool)
        pool.pool_name = str(PoolName.DEEPSEEK_V4_C4_INDEXER)
        pool.slot_page_size = 4
        pool.layer_num = 1
        pool.page_aligned_only = page_aligned_only
        pool.device_ptrs = [0]
        pool.data_ptrs = [0]
        return pool

    def _assert_lazy_release(self, pool):
        self.assertEqual(pool.free(torch.empty(0, dtype=torch.int64)), 0)
        self.assertEqual(pool.num_release_slots, 0)
        self.assertEqual(pool.release_slots, [])

        allocated = pool.alloc(6)
        free_slots_before = pool.free_slots

        pool.free(allocated[:2])

        # free() should keep the primary free-list untouched and only record
        # the released chunk for a later merge.
        self.assertIs(pool.free_slots, free_slots_before)
        self.assertEqual(pool.num_release_slots, 2)
        self.assertEqual(len(pool.release_slots), 1)
        self.assertEqual(pool.available_size(), 4)

        # Consume the primary free-list first without merging pending slots.
        self.assertTrue(torch.equal(pool.alloc(2), torch.tensor([6, 7])))
        self.assertEqual(pool.num_release_slots, 2)

        # Once the primary free-list is exhausted, alloc() merges and reuses
        # the pending slots.
        self.assertTrue(torch.equal(pool.alloc(2), torch.tensor([0, 1])))
        self.assertEqual(pool.num_release_slots, 0)
        self.assertEqual(pool.release_slots, [])
        self.assertEqual(pool.available_size(), 0)

        pool.free(torch.tensor([0, 1]))
        pool.clear()
        self.assertEqual(pool.num_release_slots, 0)
        self.assertEqual(pool.release_slots, [])
        self.assertEqual(pool.available_size(), 8)

        # Exercise the general merge path with multiple released chunks.
        allocated = pool.alloc(8)
        pool.free(allocated[:2])
        pool.free(allocated[2:4])
        self.assertEqual(len(pool.release_slots), 2)
        self.assertTrue(torch.equal(pool.alloc(4), torch.tensor([0, 1, 2, 3])))
        self.assertEqual(pool.num_release_slots, 0)
        self.assertEqual(pool.release_slots, [])

    def test_mamba_pool_lazy_release(self):
        self._assert_lazy_release(self._make_mamba_pool())

    def test_mamba_host_preserves_empty_pp_stage(self):
        pool = MambaPool.__new__(MambaPool)
        pool.mamba_layer_ids = []
        pool.mamba_cache = SimpleNamespace(
            temporal=torch.empty((0, 5, 2, 2)),
            conv=[torch.empty((0, 5, 3, 2))],
        )
        pool._slot_siblings = []
        (info,) = pool.get_device_pool_infos()
        info.buffer_info.validate(layer_ids=info.layer_ids)
        # CPU buffers: keep the XPU refusal off when this runs on an XPU host.
        with unittest.mock.patch.object(mamba_pool_host, "_is_xpu", False):
            host = MambaPoolHost(
                info.buffer_info,
                host_to_device_ratio=2,
                host_size=0,
                device_capacity=4,
                layout="page_first",
                pin_memory=False,
            )
        try:
            self.assertEqual(info.layer_ids, ())
            self.assertEqual(host.num_mamba_layers, 0)
            self.assertEqual(host.size_per_token, 0)
            self.assertEqual(host.size, 9)
            self.assertEqual(host.kv_buffer, [])
        finally:
            host.destroy()

    def test_deepseek_v4_pool_lazy_release(self):
        pool = self._make_deepseek_v4_pool()
        self._assert_lazy_release(pool)

        # Preserve the pool's page-aligned allocation behavior.
        pool.clear()
        self.assertEqual(len(pool.alloc(1)), 2)

    def test_grouped_page_rows_reject_unaligned_transfers(self):
        # FP4 indexer rows group their slots, so a partial page has no
        # well-defined token-granular copy and must not silently fall back.
        pool = self._make_transfer_pool(page_aligned_only=True)
        unaligned = torch.arange(3, dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "page-aligned"):
            pool.backup_from_device_all_layer(None, unaligned, unaligned, "direct")
        with self.assertRaisesRegex(ValueError, "page-aligned"):
            pool.load_to_device_per_layer(None, unaligned, unaligned, 0, "direct")

    def test_fused_page_rows_keep_token_granular_transfers(self):
        pool = self._make_transfer_pool(page_aligned_only=False)
        unaligned = torch.arange(3, dtype=torch.int64)
        with unittest.mock.patch(
            "sglang.srt.mem_cache.memory_pool_host.transfer_cache_dsv4_mla"
        ) as transfer:
            pool.backup_from_device_all_layer(None, unaligned, unaligned, "direct")
            pool.load_to_device_per_layer(None, unaligned, unaligned, 0, "direct")
        self.assertEqual(transfer.call_count, 2)

    def test_logical_pool_lazy_release(self):
        pool = self._make_logical_pool()
        self._assert_lazy_release(pool)

        # Preserve the logical pool's strict page-alignment checks.
        pool.clear()
        with self.assertRaises(ValueError):
            pool.alloc(1)
        with self.assertRaises(ValueError):
            pool.free(torch.tensor([0]))


class TestHostMemoryBudget(CustomTestCase):
    # Pinned so the two budget reads below see identical free memory; the real
    # psutil value drifts between calls and would flake the equality checks.
    _AVAILABLE = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 64 * (1024**3)

    def _budget_with_ranks(self, ranks):
        # Deliberate single-accessor stub: isolates the budget math from the
        # topology derivation, which the ranks_per_host case below covers.
        with (
            unittest.mock.patch.object(base, "ranks_per_host", return_value=ranks),
            unittest.mock.patch.object(
                base, "available_host_memory_bytes", return_value=self._AVAILABLE
            ),
        ):
            return base.host_memory_budget_bytes()

    def test_budget_is_split_across_co_located_ranks(self):
        solo = self._budget_with_ranks(1)
        self.assertEqual(self._budget_with_ranks(4), solo // 4)

    def test_reserve_is_taken_before_the_split(self):
        # Each rank must not get its own copy of the reserve.
        budget = self._budget_with_ranks(8)
        self.assertLessEqual(
            budget * 8, self._AVAILABLE - base.HICACHE_HOST_MEMORY_RESERVE_BYTES
        )

    def test_ranks_per_host_divides_world_size_by_nodes(self):
        with (
            get_context().override_server_args(nnodes=2, tp_size=16),
            unittest.mock.patch.object(
                torch.distributed, "is_initialized", return_value=True
            ),
        ):
            self.assertEqual(base.ranks_per_host(), 8)


class TestHostPoolGroup(CustomTestCase):
    @staticmethod
    def _backup_under_host_pressure(
        order: tuple[PoolName, ...],
    ) -> tuple[list[str], set[str], dict[PoolName, list[int]]]:
        pools = {
            name: LogicalHostPool(2, page_size=1)
            for name in (PoolName.SWA, PoolName.MAMBA)
        }
        leaves: dict[str, dict[PoolName, torch.Tensor]] = {"a": {}, "b": {}}
        for slots in leaves.values():
            for name, pool in pools.items():
                indices = pool.alloc(1)
                assert indices is not None
                slots[name] = indices

        # Independent component evictions can give SWA and Mamba opposite host LRUs.
        lru = {PoolName.SWA: ["a", "b"], PoolName.MAMBA: ["b", "a"]}
        victims: list[str] = []

        def evict(name: PoolName, size: int) -> None:
            for leaf in lru[name]:
                if pools[name].available_size() >= size:
                    break
                if leaf in leaves:
                    victims.append(leaf)
                    # A host-leaf eviction releases every component, not just name.
                    for pool_name, indices in leaves.pop(leaf).items():
                        pools[pool_name].free(indices)

        group = HostPoolGroup(
            [
                PoolEntry(
                    name=name,
                    host_pool=pool,
                    device_pool=None,
                    layer_mapper=lambda layer: layer,
                    host_evict_fn=partial(evict, name),
                )
                for name, pool in pools.items()
            ]
        )
        transfers = [
            PoolTransfer(name=name, device_indices=torch.tensor([0])) for name in order
        ]
        assert group.resolve_host_transfers(transfers) is transfers
        assert tuple(transfer.name for transfer in transfers) == order
        assert len(victims) == 1
        assert all(pool.available_size() == 0 for pool in pools.values())

        allocations = {}
        for transfer in transfers:
            assert transfer.host_indices is not None
            allocations[transfer.name] = transfer.host_indices.tolist()
        return victims, set(leaves), allocations

    def test_host_reclamation_is_independent_of_transfer_order(self):
        # Rust HashMap iteration can deliver these two orders to different TP ranks.
        swa_first = self._backup_under_host_pressure((PoolName.SWA, PoolName.MAMBA))
        mamba_first = self._backup_under_host_pressure((PoolName.MAMBA, PoolName.SWA))
        self.assertEqual(swa_first, mamba_first)

    @staticmethod
    def _group(**sizes):
        return HostPoolGroup(
            [
                PoolEntry(
                    name=PoolName(name),
                    host_pool=LogicalHostPool(size=size, page_size=1),
                    device_pool=None,
                    layer_mapper=lambda layer_id: layer_id,
                    is_primary_index_anchor=name == PoolName.KV.value,
                )
                for name, size in sizes.items()
            ]
        )

    def test_resolve_and_release_multi_pool_allocation(self):
        group = self._group(kv=4, swa=2)
        primary = group.alloc(2)
        transfers = [
            PoolTransfer(name=PoolName.SWA, device_indices=torch.arange(2)),
            PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.SWA),
        ]

        self.assertIsNotNone(
            group.resolve_host_transfers(
                transfers,
                primary_device_indices=torch.arange(2),
                primary_host_indices=primary,
            )
        )
        self.assertIs(transfers[1].host_indices, transfers[0].host_indices)
        group.free(primary)
        group.release_transfers(transfers)
        self.assertEqual(group.available_size(), 4)
        self.assertEqual(group.available_size(PoolName.SWA), 2)

    def test_resolve_rolls_back_partial_allocation(self):
        group = self._group(kv=4, swa=1, mamba=2)
        transfers = [
            PoolTransfer(name=PoolName.SWA, device_indices=torch.arange(2)),
            PoolTransfer(name=PoolName.MAMBA, device_indices=torch.arange(2)),
        ]

        self.assertIsNone(group.resolve_host_transfers(transfers))
        self.assertIsNone(transfers[0].host_indices)
        self.assertIsNone(transfers[1].host_indices)
        self.assertEqual(group.available_size(PoolName.SWA), 1)
        self.assertEqual(group.available_size(PoolName.MAMBA), 2)


class TestDSAIndexerPoolDecl(CustomTestCase):
    """The declaration is the single source of indexer host bytes. The mirror
    must not re-derive them."""

    def _stub(self):
        return SimpleNamespace(
            layer_num=5,
            layer_shard_enabled=False,
            store_dtype=torch.bfloat16,
            size=64 * 8,
            start_layer=0,
            end_layer=5,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            index_head_dim=128,
            quant_block_size=128,
            page_size=64,
            index_page_size=64,
            skip_topk_layers=[False] * 5,
        )

    def test_host_bytes_match_observed_allocation(self):
        # GLM-5.2 DSA, page 64, 5 layers, host 18192320 tokens: the server
        # allocated 12006973440 bytes (12.01 GB) for the indexer mirror.
        storage_info = make_dsa_indexer_pool_decl(self._stub()).storage_info
        self.assertEqual(storage_info.bytes_per_token_per_layer, 132)
        self.assertEqual(storage_info.page_bytes(64), 8448)
        self.assertEqual(
            storage_info.host_bytes(page_num=284256, layer_num=5, page_size=64),
            12006973440,
        )

    def test_mirror_consumes_decl(self):
        stub = self._stub()
        decl = make_dsa_indexer_pool_decl(stub)
        storage_info = decl.storage_info
        anchor = MLATokenToKVPoolHost(
            MLAHostAllocation(
                dtype=stub.store_dtype,
                kv_lora_rank=stub.kv_lora_rank,
                qk_rope_head_dim=stub.qk_rope_head_dim,
                kv_cache_dim=stub.kv_lora_rank + stub.qk_rope_head_dim,
                size_per_token=(stub.kv_lora_rank + stub.qk_rope_head_dim)
                * stub.store_dtype.itemsize
                * stub.layer_num,
            ),
            device_capacity_tokens=stub.size,
            start_layer=stub.start_layer,
            end_layer=stub.end_layer,
            target_layer_num=stub.layer_num,
            host_to_device_ratio=2,
            host_size=0,
            page_size=64,
            layout="page_first",
            pin_memory=False,
        )
        mirror = DSAIndexerPoolHost(
            decl=decl,
            anchor_host=anchor,
            pin_memory=False,
            is_dummy=True,
        )
        self.assertEqual(mirror.layout, anchor.layout)
        self.assertEqual(mirror.indexer_page_stride_size, storage_info.page_bytes(64))
        self.assertEqual(
            mirror.get_size_per_token(), storage_info.bytes_per_token_per_layer * 5
        )
        self.assertEqual(
            storage_info.host_bytes(
                page_num=anchor.page_num, layer_num=5, page_size=64
            ),
            anchor.page_num * mirror.indexer_layout_dim,
        )

    def test_mirror_is_compact_over_layers_that_own_index_buffers(self):
        """Shared-topk layers have 0-row device buffers. Mirroring or
        transferring them dereferences a null pointer. The mirror must cover
        only the declared layers and translate packed-draft layer ids
        relative to that compact count."""
        stub = self._stub()
        stub.skip_topk_layers = [False, True, True, False, True]
        decl = make_dsa_indexer_pool_decl(stub)
        self.assertEqual(decl.owned_device_layers, (0, 3))
        anchor = MLATokenToKVPoolHost(
            MLAHostAllocation(
                dtype=stub.store_dtype,
                kv_lora_rank=stub.kv_lora_rank,
                qk_rope_head_dim=stub.qk_rope_head_dim,
                kv_cache_dim=stub.kv_lora_rank + stub.qk_rope_head_dim,
                size_per_token=(stub.kv_lora_rank + stub.qk_rope_head_dim)
                * stub.store_dtype.itemsize
                * stub.layer_num,
            ),
            device_capacity_tokens=stub.size,
            start_layer=stub.start_layer,
            end_layer=stub.end_layer,
            target_layer_num=stub.layer_num,
            host_to_device_ratio=2,
            host_size=0,
            page_size=64,
            layout="page_first",
            pin_memory=False,
        )
        mirror = DSAIndexerPoolHost(
            decl=decl,
            anchor_host=anchor,
            pin_memory=False,
            is_dummy=True,
        )
        self.assertEqual(mirror.layer_num, 2)
        self.assertEqual(
            mirror.get_size_per_token(), decl.storage_info.bytes_per_token_per_layer * 2
        )
        self.assertEqual(mirror._owned_device_layer_ids(stub), [0, 3])
        self.assertEqual(mirror._host_layer_index(3), 1)
        self.assertFalse(mirror._is_device_layer_owned(stub, 1))
        # packed draft depth 0 arrives as device layer_num + 0 and lands after the live layers
        self.assertEqual(mirror._draft_host_layer(stub.layer_num), 2)


class TestMambaHostPoolOnXpu(CustomTestCase):
    def test_refused_at_construction(self):
        state = MambaStateBufferInfo(
            temporal=torch.zeros(1, 4, 2, 2), conv=(torch.zeros(1, 4, 3, 2),)
        )
        with (
            unittest.mock.patch.object(mamba_pool_host, "_is_xpu", True),
            self.assertRaisesRegex(ValueError, "hybrid Mamba models on XPU"),
        ):
            MambaPoolHost(
                state,
                host_to_device_ratio=2,
                host_size=0,
                device_capacity=4,
                layout="page_first",
                pin_memory=False,
            )


class TestCompressedHostTier(CustomTestCase):
    """SGLANG_HICACHE_COMPRESS: the slot format, the numpy reference codec and the spill-tail bookkeeping
    (the GPU encoder / decoder are checked against the reference on device)."""

    @classmethod
    def setUpClass(cls):
        import numpy as np

        from sglang.srt.mem_cache import hicache_compress as hc

        cls.np, cls.hc = np, hc
        rng = np.random.default_rng(7)
        # FP8-like bytes: a few hot exponents per channel, so the code is far from flat.
        hot = rng.integers(0x20, 0x60, size=(8,))

        def sample(shape):
            base = hot[rng.integers(0, len(hot), size=shape)]
            return ((base + rng.integers(0, 8, size=shape)) | (rng.integers(0, 2, size=shape) << 7)).astype(np.uint8)

        cls.sample = staticmethod(sample)
        kv = sample((4, 64, hc.KV_LAYERS * hc.KV_ROW))
        idx = sample((8, hc.IDX_ROWS, hc.IDX_LAYERS * hc.IDX_D))
        gk, lk = hc._build_pool(hc._chan_hist(kv, hc.KV_LAYERS * hc.KV_ROW), hc.KV_GROUPS, hc.LMAX)
        gi, li = hc._build_pool(hc._chan_hist(idx, hc.IDX_LAYERS * hc.IDX_D), hc.IDX_GROUPS, hc.LMAX)
        kv_grp = np.empty((hc.KV_BLOCKS, hc.KV_ROW), dtype=np.uint8)
        for layer in range(hc.KV_LAYERS):
            kv_grp[2 * layer] = gk.reshape(hc.KV_LAYERS, hc.KV_ROW)[layer]
            kv_grp[2 * layer + 1] = gk.reshape(hc.KV_LAYERS, hc.KV_ROW)[layer] + hc.KV_GROUPS
        cls.tables = hc.Tables(np.concatenate([lk, lk]), kv_grp, li, gi, {}, 0)
        cls.tables.table_id = hc.tables_id(cls.tables.kv_lens, kv_grp, li, gi)
        hc.validate_tables(cls.tables)

    def test_runtime_tables(self):
        """SGLANG_HICACHE_COMPRESS_TABLES=runtime: the bootstrap tables store every page raw (spill), and tables
        built from write-back histograms are valid and compress."""
        np, hc = self.np, self.hc
        boot = hc.bootstrap_tables()
        page = self.sample((hc.KV_BLOCKS, hc.KV_PAGE, hc.KV_ROW))
        slot, tail = hc.ref_encode_kv_page(page, boot, hc.kv_geometry(), tail_id=0)
        self.assertTrue(hc.unpack_header(slot[: hc.HDR_BYTES])["spill"])
        np.testing.assert_array_equal(hc.ref_decode_kv_page(slot, tail[None, :], boot, hc.kv_geometry()), page)
        rng = np.random.default_rng(3)
        kv = (0x30 + rng.integers(0, 4, size=(4, 64, hc.KV_LAYERS * hc.KV_ROW))).astype(np.uint8)  # ~2 bits / byte
        H = hc._chan_hist(kv, hc.KV_LAYERS * hc.KV_ROW)
        HI = hc._chan_hist(self.sample((8, hc.IDX_ROWS, hc.IDX_LAYERS * hc.IDX_D)), hc.IDX_LAYERS * hc.IDX_D)
        t = hc.tables_from_hist(H, H, HI, {"source": "runtime"})
        self.assertLess(t.meta["bits_K"], 3.0)
        blocks = kv[:1].reshape(hc.KV_PAGE, hc.KV_LAYERS, hc.KV_ROW).transpose(1, 0, 2)
        page = np.stack([blocks, blocks], 1).reshape(hc.KV_BLOCKS, hc.KV_PAGE, hc.KV_ROW)
        slot, tail = hc.ref_encode_kv_page(page, t, hc.kv_geometry())
        self.assertIsNone(tail)
        np.testing.assert_array_equal(hc.ref_decode_kv_page(slot, None, t, hc.kv_geometry()), page)

    def test_geometry_matches_interface(self):
        hc = self.hc
        kv, idx = hc.kv_geometry(0.795), hc.idx_geometry(fraction=0.823)
        self.assertEqual((kv.raw, kv.slot, kv.payload, kv.tail_len, kv.tail_stride), (851968, 677376, 677312, 174656, 174720))
        self.assertEqual((idx.raw, idx.slot, idx.payload, idx.tail_len, idx.tail_stride), (26624, 22016, 21952, 4672, 4736))

    def test_header_round_trip(self):
        hc = self.hc
        off = list(range(4, 4 + 27 * 3, 3))
        h = hc.unpack_header(hc.pack_header(off, spill=False, table_tag=0xBEEF))
        self.assertEqual(list(h["off"]), off)
        self.assertEqual((h["magic"], h["version"], h["spill"], h["tail_id"], h["table_tag"]), (0xC4, 1, False, hc.NO_TAIL, 0xBEEF))
        h = hc.unpack_header(hc.pack_header([], spill=True, tail_id=12345))
        self.assertEqual((h["spill"], h["tail_id"], int(h["off"].sum())), (True, 12345, 0))

    def test_canonical_codes_are_complete_and_decodable(self):
        np, hc = self.np, self.hc
        enc, lut = hc.build_codes(self.tables.kv_lens)
        for g in (0, 17):
            for s in range(256):
                code, n = int(enc[g, s] & 0xFFFF), int(enc[g, s] >> 16)
                e = int(lut[g, code << (hc.LMAX - n)])
                self.assertEqual((e & 0xFF, e >> 8), (s, n))
        with self.assertRaises(ValueError):
            hc.build_codes(np.full((1, 256), 7))  # incomplete prefix code

    def test_reference_block_round_trip(self):
        np, hc = self.np, self.hc
        enc, lut = hc.build_codes(self.tables.kv_lens)
        block = self.sample((hc.KV_PAGE, hc.KV_ROW))
        for b in (0, 25):
            words = hc.ref_encode_block(block, self.tables.kv_grp[b], enc, 1, hc.KV_PAGE, hc.KV_ROW)
            self.assertLess(4 * len(words), block.size)
            out = hc.ref_decode_block(words, self.tables.kv_grp[b], lut, 1, hc.KV_PAGE, hc.KV_ROW)
            self.assertTrue(np.array_equal(out, block.reshape(-1)))
        # Any bytes encode (all 256 symbols have codes), even when the block grows.
        noise = np.random.default_rng(1).integers(0, 256, size=(hc.KV_PAGE, hc.KV_ROW), dtype=np.uint8)
        words = hc.ref_encode_block(noise, self.tables.kv_grp[3], enc, 1, hc.KV_PAGE, hc.KV_ROW)
        self.assertTrue(np.array_equal(hc.ref_decode_block(words, self.tables.kv_grp[3], lut, 1, hc.KV_PAGE, hc.KV_ROW), noise.reshape(-1)))

    def test_indexer_page_fits_or_spills_losslessly(self):
        np, hc = self.np, self.hc
        geom = hc.idx_geometry(fraction=0.823)
        page = self.sample((hc.IDX_LAYERS, hc.IDX_ITEM))
        slot, tail = hc.ref_encode_idx_page(page, self.tables, geom)
        self.assertIsNone(tail)
        self.assertFalse(hc.unpack_header(slot[: hc.HDR_BYTES])["spill"])
        self.assertTrue(np.array_equal(hc.ref_decode_idx_page(slot, None, self.tables, geom), page))
        noise = np.random.default_rng(2).integers(0, 256, size=(hc.IDX_LAYERS, hc.IDX_ITEM), dtype=np.uint8)
        with self.assertRaises(ValueError):
            hc.ref_encode_idx_page(noise, self.tables, geom)  # no tail reserved
        slot, tail = hc.ref_encode_idx_page(noise, self.tables, geom, tail_id=3)
        tails = np.zeros((4, geom.tail_stride), dtype=np.uint8)
        tails[3, : tail.size] = tail
        h = hc.unpack_header(slot[: hc.HDR_BYTES])
        self.assertEqual((h["spill"], h["tail_id"]), (True, 3))
        self.assertTrue(np.array_equal(hc.ref_decode_idx_page(slot, tails, self.tables, geom), noise))

    def test_table_file_round_trip(self):
        import os
        import tempfile

        hc = self.hc
        t = self.tables
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.npz")
            saved = hc.save_tables(path, t.kv_lens, t.kv_grp, t.idx_lens, t.idx_grp, {"source": "unit"})
            loaded = hc.load_tables(path)
        self.assertEqual(loaded.table_id, saved.table_id)
        self.assertEqual(loaded.table_id, t.table_id)

    def _book(self, page_num, n_tail):
        from sglang.srt.mem_cache.pool_host.compressed import TailBook

        np = self.np
        spilled = np.zeros(page_num, dtype=bool)
        book = TailBook(page_num)
        book.add_kind("kv", n_tail, lambda pages: spilled[pages])
        book.add_kind("idx", n_tail, lambda pages: spilled[pages])
        return book, spilled

    class _Event:
        def __init__(self):
            self.done = False

        def query(self):
            return self.done

    def test_tail_book_random_sequence_keeps_its_invariants(self):
        np = self.np
        rng = np.random.default_rng(11)
        page_num, n_tail = 64, 24
        book, spilled = self._book(page_num, n_tail)
        allocated = set()
        events = []
        for step in range(100_000):
            op = rng.integers(0, 4)
            if op == 0:  # alloc 1-4 pages
                free_pages = np.array(sorted(set(range(page_num)) - allocated), dtype=np.int64)
                if free_pages.size:
                    pages = rng.choice(free_pages, size=min(free_pages.size, int(rng.integers(1, 5))), replace=False)
                    if book.reserve(pages):
                        allocated.update(pages.tolist())
            elif op == 1 and allocated:  # write back allocated pages still holding a tail (some spill)
                holding = [p for p in sorted(allocated) if book.kinds["kv"]["of_page"][p] >= 0]
                if not holding:
                    continue
                pages = np.array(rng.choice(holding, size=min(len(holding), 3), replace=False), dtype=np.int64)
                ev = self._Event()
                for kind in ("kv", "idx"):
                    book.on_backup(kind, pages, book.tails_for(kind, pages), ev)
                spilled[pages] = rng.random(pages.size) < 0.2
                events.append(ev)
            elif op == 2 and events:  # complete the oldest write-back
                events.pop(0).done = True
                book.poll()
            elif op == 3 and allocated:  # free a page (possibly while its write-back is in flight)
                p = np.array([rng.choice(sorted(allocated))], dtype=np.int64)
                allocated.discard(int(p[0]))
                book.release_pages(p)
                spilled[p] = False
            if step % 997 == 0:
                for kind, k in book.kinds.items():
                    owned = k["of_page"][k["of_page"] >= 0]
                    free = k["free"][: k["top"]]
                    self.assertEqual(len(set(owned.tolist())), owned.size, "a tail owned by two pages")
                    self.assertFalse(set(owned.tolist()) & set(free.tolist()), "an owned tail is also free")
                    self.assertLessEqual(owned.size + free.size, n_tail)
                    self.assertTrue((k["of_page"][list(set(range(page_num)) - allocated)] == -1).all())
        for ev in events:
            ev.done = True
        book.poll()
        for p in sorted(allocated):
            book.release_pages(np.array([p], dtype=np.int64))
        for k in book.kinds.values():
            self.assertEqual(k["top"], n_tail, "tails leaked")
            self.assertTrue((k["inflight"] == 0).all())

    def test_tail_of_a_page_freed_in_flight_returns_only_at_completion(self):
        np = self.np
        book, spilled = self._book(8, 2)
        pages = np.array([0, 1], dtype=np.int64)
        self.assertTrue(book.reserve(pages))
        ev = self._Event()
        book.on_backup("kv", pages, book.tails_for("kv", pages), ev)
        book.on_backup("idx", pages, book.tails_for("idx", pages), ev)
        book.release_pages(pages)
        self.assertFalse(book.reserve(np.array([2], dtype=np.int64)))  # the encoder may still spill into them
        ev.done = True
        self.assertTrue(book.reserve(np.array([2, 3], dtype=np.int64)))

    def test_two_write_backs_in_flight_return_the_tail_once(self):
        np = self.np
        book, spilled = self._book(4, 2)
        pages = np.array([1], dtype=np.int64)
        book.reserve(pages)
        ev1, ev2 = self._Event(), self._Event()
        for ev in (ev1, ev2):
            for kind in ("kv", "idx"):
                book.on_backup(kind, pages, book.tails_for(kind, pages), ev)
        ev1.done = True
        book.poll()
        self.assertEqual(book.free_tails("kv"), 1)  # the second write-back may still spill into it
        ev2.done = True
        book.poll()
        self.assertEqual((book.free_tails("kv"), book.free_tails("idx")), (2, 2))
        book.release_pages(pages)
        self.assertEqual((book.free_tails("kv"), book.free_tails("idx")), (2, 2))

    def test_spilled_page_keeps_its_tail_until_free(self):
        np = self.np
        book, spilled = self._book(8, 2)
        pages = np.array([0, 1], dtype=np.int64)
        book.reserve(pages)
        ev = self._Event()
        for kind in ("kv", "idx"):
            book.on_backup(kind, pages, book.tails_for(kind, pages), ev)
        spilled[0] = True
        ev.done = True
        book.poll()
        self.assertEqual((book.free_tails("kv"), book.free_tails("idx")), (1, 1))
        self.assertGreaterEqual(int(book.kinds["kv"]["of_page"][0]), 0)
        book.release_pages(np.array([0], dtype=np.int64))
        self.assertEqual((book.free_tails("kv"), book.free_tails("idx")), (2, 2))

    def test_pool_alloc_refused_without_tails_returns_its_slots(self):
        from sglang.srt.mem_cache.pool_host.compressed import CompressedMHATokenToKVPoolHost

        pool = CompressedMHATokenToKVPoolHost.__new__(CompressedMHATokenToKVPoolHost)
        pool.lock = threading.RLock()
        pool.page_size, pool.size, pool.dcp_size, pool.device = 4, 4 * 8, 1, "cpu"
        pool.book, _ = self._book(8, 3)
        base.HostKVCache.clear(pool)
        self.assertIsNotNone(pool.alloc(8))  # 2 pages, 2 tails
        before = pool.available_size()
        self.assertIsNone(pool.alloc(8))  # 1 tail left: refused, slots returned
        self.assertEqual(pool.available_size(), before)
        got = pool.alloc(4)
        self.assertIsNotNone(got)
        pool.free(got)
        self.assertEqual(pool.book.free_tails("kv"), 1)


if __name__ == "__main__":
    unittest.main()
