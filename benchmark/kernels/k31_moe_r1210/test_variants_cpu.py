"""CPU-only wiring and padded-schedule checks; no Torch/CUDA imports."""

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import unittest


class FakeParams:
    def __init__(
        self,
        problem_shape_ntile_mnl,
        cluster_shape_mnk,
        swizzle_size=1,
        raster_along_m=True,
    ):
        self.problem_shape_ntile_mnl = problem_shape_ntile_mnl
        self.cluster_shape_mnk = cluster_shape_mnk
        self.swizzle_size = swizzle_size
        self.raster_along_m = raster_along_m
        m, n, l = problem_shape_ntile_mnl
        cm, cn, _ = cluster_shape_mnk
        self.cluster_m = math.ceil(m / cm)
        self.cluster_n = math.ceil(n / cn)
        if swizzle_size > 1:
            assert not raster_along_m
            self.cluster_m = math.ceil(self.cluster_m / swizzle_size) * swizzle_size
        self.schedule_count = self.cluster_m * self.cluster_n * l


class FakeStock:
    def __init__(self, raster_along_m=False):
        self.raster_along_m = raster_along_m

    @staticmethod
    def _compute_grid(c, tile_shape, cluster, max_active, raster_along_m=False):
        params = FakeParams(c, (*cluster, 1), raster_along_m=raster_along_m)
        return params, (*cluster, min(max_active, params.schedule_count))


class VariantsTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("variants.py")
        spec = importlib.util.spec_from_file_location("variants_cpu_check", path)
        self.v = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.v)
        self.fc1 = lambda **kw: kw
        self.fc2 = lambda **kw: kw
        self.core = SimpleNamespace(
            blockscaled_contiguous_gather_grouped_gemm_act_fusion=self.fc1,
            blockscaled_contiguous_grouped_gemm_finalize_fusion=self.fc2,
        )
        self.factory = lambda: FakeStock
        self.cache = {"served": object()}
        self.gather = SimpleNamespace(
            _sm107_swiglu_kernel_cls=self.factory, _gather_kernel_cache=self.cache
        )
        modules = {
            "flashinfer.fused_moe.cute_dsl.fused_moe": self.core,
            "flashinfer.fused_moe.cute_dsl."
            "blockscaled_contiguous_gather_grouped_gemm_act_fusion": self.gather,
            "cutlass.utils": SimpleNamespace(PersistentTileSchedulerParams=FakeParams),
        }
        self.v.import_module = modules.__getitem__

    def test_switch_and_restore(self):
        sequence = (
            "served",
            "fc1_swizzle4",
            "fc1_m_fast",
            "fc1_swizzle8",
            "both_m_fast",
            "fc1_swizzle4",
            "served",
        )
        arm_caches = {}
        for name in sequence:
            self.v.set_variant(name)
            first = self.core.blockscaled_contiguous_gather_grouped_gemm_act_fusion()
            second = self.core.blockscaled_contiguous_grouped_gemm_finalize_fusion()
            self.assertEqual(first, {"raster_along_m": True} if name != "served" else {})
            self.assertEqual(
                second, {"raster_along_m": True} if name == "both_m_fast" else {}
            )
            if name.startswith("fc1_swizzle"):
                cache = self.gather._gather_kernel_cache
                self.assertIsNot(cache, self.cache)
                if name in arm_caches:
                    self.assertIs(cache, arm_caches[name])
                else:
                    arm_caches[name] = cache
                cls = self.gather._sm107_swiglu_kernel_cls()
                self.assertTrue(cls(raster_along_m=False).raster_along_m)
                self.assertTrue(cls(False).raster_along_m)
            else:
                self.assertIs(self.gather._sm107_swiglu_kernel_cls, self.factory)
                self.assertIs(self.gather._gather_kernel_cache, self.cache)
        self.assertIsNot(arm_caches["fc1_swizzle4"], arm_caches["fc1_swizzle8"])
        self.assertIs(self.core.blockscaled_contiguous_gather_grouped_gemm_act_fusion, self.fc1)
        self.assertIs(self.core.blockscaled_contiguous_grouped_gemm_finalize_fusion, self.fc2)
        with self.assertRaises(ValueError):
            self.v.set_variant("invalid")

    def test_grid_and_logical_shape_preserved(self):
        for group in (4, 8):
            self.v.set_variant(f"fc1_swizzle{group}")
            cls = self.gather._sm107_swiglu_kernel_cls()
            for shape in ((1, 1, 1), (5, 3, 1), (17, 24, 1), (2935, 24, 1)):
                old, old_grid = FakeStock._compute_grid(shape, (128, 128, 256), (1, 1), 212)
                new, new_grid = cls._compute_grid(shape, (128, 128, 256), (1, 1), 212)
                self.assertEqual(new_grid, old_grid)
                self.assertEqual(new.problem_shape_ntile_mnl, old.problem_shape_ntile_mnl)
                self.assertFalse(new.raster_along_m)
                self.assertEqual(new.swizzle_size, group)
                self.assertEqual(new.schedule_count, math.ceil(shape[0] / group) * group * shape[1])

    def test_padded_work_requires_skip_not_break(self):
        # Emulate the documented DSL layout: M%G, N, M//G. This deliberately
        # includes nonmultiple live/capacity M and persistent-grid sizes.
        def visit(valid_m, capacity_m, n, group, grid, early_break):
            count = math.ceil(capacity_m / group) * group * n
            seen = []
            for pid in range(min(grid, count)):
                for i in range(pid, count, min(grid, count)):
                    m = i // (group * n) * group + i % group
                    col = i % (group * n) // group
                    if m < valid_m:
                        seen.append((m, col))
                    elif early_break:
                        break
            return seen

        for group in (4, 8):
            for valid_m, capacity_m, n, grid in (
                (1, 3, 1, 1),
                (5, 8, 3, 3),
                (10, 17, 24, 212),
                (2931, 2935, 24, 212),
            ):
                seen = visit(valid_m, capacity_m, n, group, grid, False)
                self.assertEqual(len(seen), valid_m * n)
                self.assertEqual(set(seen), {(m, j) for m in range(valid_m) for j in range(n)})
        self.assertLess(len(visit(5, 8, 3, 4, 3, True)), 5 * 3)


if __name__ == "__main__":
    unittest.main()
