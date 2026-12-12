import unittest
from types import SimpleNamespace

import torch
from sglang.srt.managers.warmup_fill_kv import GLMWarmupKV
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestGLMWarmupKV(unittest.TestCase):
    def test_only_new_slots_and_their_index_keys_and_scales_are_zeroed(self):
        page_size, key_bytes, scale_bytes = 64, 128, 4
        pool = object.__new__(DSATokenToKVPool)
        pool.page_size = pool.index_page_size = page_size
        pool.dtype = torch.float8_e4m3fn
        pool.use_fp4_indexer = False
        pool.index_head_dim = key_bytes
        pool.kv_buffer = [
            torch.full((3 * page_size, 1, 576), 17, dtype=torch.uint8) for _ in range(2)
        ]
        width = page_size * (key_bytes + scale_bytes)
        index = torch.full((3, width), 17, dtype=torch.uint8)
        # The second target layer reuses top-k and owns no index pages.
        pool.index_key_cache = SimpleNamespace(buffer=[index, index[:0]])
        fill = GLMWarmupKV(SimpleNamespace(token_to_kv_pool=pool))
        slots = [65, 127, 128]
        expected_kv = pool.kv_buffer[0].clone()
        expected_index = index.clone()
        for slot in slots:
            expected_kv[slot].zero_()
            page, offset = divmod(slot, page_size)
            start = offset * key_bytes
            expected_index[page, start : start + key_bytes].zero_()
            start = page_size * key_bytes + offset * scale_bytes
            expected_index[page, start : start + scale_bytes].zero_()

        waited = []

        def wait_until(layer):
            waited.append(layer)
            self.assertTrue((pool.kv_buffer[layer] == 17).all())

        # Atrium registers the active counter after scheduler construction.
        pool.layer_transfer_counter = SimpleNamespace(wait_until=wait_until)
        fill.zero(SimpleNamespace(out_cache_loc=torch.tensor(slots, dtype=torch.int32)))

        self.assertEqual(waited, [0, 1])
        for kv in pool.kv_buffer:
            self.assertTrue(torch.equal(kv, expected_kv))
        self.assertTrue(torch.equal(index, expected_index))


if __name__ == "__main__":
    unittest.main()
