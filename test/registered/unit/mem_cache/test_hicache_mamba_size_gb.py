"""SGLANG_HICACHE_MAMBA_SIZE_GB: pinned Mamba share of --hicache-size."""

import os
import unittest
from unittest import mock

from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _pinned_mamba_host_gb,
)


class TestPinnedMambaHostGB(unittest.TestCase):
    def test_unset_keeps_proportional_split(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_HICACHE_MAMBA_SIZE_GB", None)
            self.assertIsNone(_pinned_mamba_host_gb(40))

    def test_pinned_value(self):
        with mock.patch.dict(os.environ, {"SGLANG_HICACHE_MAMBA_SIZE_GB": "12.5"}):
            self.assertEqual(_pinned_mamba_host_gb(40), 12.5)

    def test_out_of_range(self):
        for bad in ("0", "40", "55"):
            with mock.patch.dict(os.environ, {"SGLANG_HICACHE_MAMBA_SIZE_GB": bad}):
                with self.assertRaises(ValueError):
                    _pinned_mamba_host_gb(40)


if __name__ == "__main__":
    unittest.main()
