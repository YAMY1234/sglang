"""Zero-copy persistent checkpoint ownership, independent of speculative math."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")

if not torch.cuda.is_available():
    import pytest

    pytest.skip("snapshot pool needs CUDA", allow_module_level=True)

from sglang.srt.configs.mamba_utils import (
    KimiLinearCacheParams,
    KimiLinearStateShape,
)
from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.mamba_snapshot_pool import MambaSnapshotPool
from sglang.srt.mem_cache.memory_pool import MambaPool


def _pool(capacity=2):
    params = KimiLinearCacheParams(
        shape=KimiLinearStateShape.create(
            tp_world_size=1, num_heads=2, head_dim=16, num_spec=3
        ),
        layers=[1, 4],
    )
    with patch.object(MambaPool, "_warmup_fused_copy_slot_kernel"):
        pool = MambaPool(
            size=3,
            spec_state_size=3,
            cache_params=params,
            mamba_layer_ids=params.layers,
            device="cuda",
            speculative_num_draft_tokens=3,
            speculative_eagle_topk=1,
            enable_linear_replayssm_spec=True,
            persistent_state_capacity=capacity,
        )
    return pool, params


def _request(row):
    return SimpleNamespace(kv=SimpleNamespace(req_pool_idx=row))


class TestMambaSnapshotPool(unittest.TestCase):
    def test_persistent_only_capacity_and_stable_registration(self):
        baseline, params = _pool(0)
        pool, _ = _pool(2)
        self.assertEqual(pool.size, baseline.size)
        self.assertEqual(pool.mamba_cache.temporal.shape[1], 6)
        for name in (
            "replayssm_d", "replayssm_k", "replayssm_g", "replayssm_rawv",
            "replayssm_rawk", "replayssm_beta",
        ):
            self.assertEqual(
                getattr(pool.mamba_cache, name).shape,
                getattr(baseline.mamba_cache, name).shape,
            )
        self.assertEqual(
            pool.mamba_cache.intermediate_conv_window[0].shape,
            baseline.mamba_cache.intermediate_conv_window[0].shape,
        )
        self.assertEqual(
            pool.get_kv_size_bytes() - baseline.get_kv_size_bytes(),
            2 * params.mamba_cache_per_req,
        )
        ptrs = pool.get_contiguous_buf_infos()[0]
        bridge = MambaSnapshotPool(pool, 2)
        cell = bridge.reserve_snapshot(1, 7)
        self.assertEqual(ptrs, pool.get_contiguous_buf_infos()[0])
        self.assertEqual(cell.source_slot, 1)
        self.assertEqual(cell.replacement_slot, 4)

    def test_commit_quiet_recycles_source_without_changing_native_capacity(self):
        pool, _ = _pool()
        bridge = MambaSnapshotPool(pool, 2)
        allocator = MambaSlotAllocator(3, "cuda")
        cell = bridge.reserve_snapshot(1, 7)
        self.assertFalse(bridge.source_quiet(cell))
        self.assertFalse(bridge.release_snapshot(cell))
        self.assertEqual(bridge.read_map[1].item(), 1)
        self.assertEqual(bridge.logical_slot_for_physical(4), 1)
        with self.assertRaises(KeyError):
            bridge.logical_slot_for_physical(1)
        bridge.commit_state_slots(torch.tensor([1, -1], device="cuda"))
        bridge.complete_commit([_request(7)])
        torch.cuda.synchronize()
        self.assertTrue(bridge.source_quiet(cell))
        self.assertEqual(bridge.read_map[1].item(), 4)
        self.assertEqual(bridge.read_map[-1].item(), -1)
        self.assertTrue(bridge.release_snapshot(cell))
        self.assertEqual(bridge.available_size(), 2)
        self.assertEqual(allocator.available_size(), 3)

    def test_release_before_first_commit_rebinds_and_can_exchange_again(self):
        pool, _ = _pool()
        bridge = MambaSnapshotPool(pool, 2)
        cell = bridge.reserve_snapshot(1, 7)
        bridge.before_free(_request(7))
        torch.cuda.synchronize()
        self.assertTrue(bridge.release_snapshot(cell))
        self.assertEqual(bridge.read_map[1].item(), 4)
        successor = bridge.reserve_snapshot(1, 8)
        self.assertEqual((successor.source_slot, successor.replacement_slot), (4, 1))
        self.assertEqual(bridge.logical_slot_for_physical(1), 1)

    def test_reset_preserves_snapshot_ownership_and_native_logical_range(self):
        pool, _ = _pool()
        bridge = MambaSnapshotPool(pool, 2)
        allocator = MambaSlotAllocator(3, "cuda")
        first = bridge.reserve_snapshot(1, 7)
        second = bridge.reserve_snapshot(2, 8)
        self.assertIsNone(bridge.reserve_snapshot(3, 9))
        bridge.before_reset()
        allocator.clear()
        torch.cuda.synchronize()
        self.assertEqual(allocator.free_slots.tolist(), [1, 2, 3])
        self.assertEqual(bridge.read_map.tolist(), [0, 4, 5, 3, -1])
        self.assertTrue(bridge.release_snapshot(first))
        self.assertTrue(bridge.release_snapshot(second))
        self.assertEqual(bridge.logical_slot_for_physical(5), 2)
        self.assertEqual(bridge.available_size(), 2)


if __name__ == "__main__":
    unittest.main()
