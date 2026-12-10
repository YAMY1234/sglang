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
        self.finalize_factory = lambda: FakeStock
        self.finalize_cache = {"served": object()}
        self.finalize = SimpleNamespace(
            _sm107_finalize_kernel_cls=self.finalize_factory,
            _finalize_kernel_cache=self.finalize_cache,
        )
        modules = {
            "flashinfer.fused_moe.cute_dsl.fused_moe": self.core,
            "flashinfer.fused_moe.cute_dsl."
            "blockscaled_contiguous_gather_grouped_gemm_act_fusion": self.gather,
            "flashinfer.fused_moe.cute_dsl."
            "blockscaled_contiguous_grouped_gemm_finalize_fusion": self.finalize,
            "cutlass.utils": SimpleNamespace(PersistentTileSchedulerParams=FakeParams),
        }
        self.v.import_module = modules.__getitem__

    def test_switch_and_restore(self):
        sequence = (
            "served",
            "fc1_swizzle4",
            "both_g128",
            "fc1_m_fast",
            "both_g160",
            "fc1_swizzle8",
            "both_g192",
            "both_m_fast",
            "fc1_swizzle4",
            "both_g160",
            "served",
        )
        arm_caches = {}
        for name in sequence:
            self.v.set_variant(name)
            first = self.core.blockscaled_contiguous_gather_grouped_gemm_act_fusion()
            second = self.core.blockscaled_contiguous_grouped_gemm_finalize_fusion()
            self.assertEqual(
                first,
                {"raster_along_m": True}
                if name.startswith("fc1_") or name == "both_m_fast"
                else {},
            )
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
            elif name.startswith("both_g"):
                caches = (
                    self.gather._gather_kernel_cache,
                    self.finalize._finalize_kernel_cache,
                )
                self.assertIsNot(caches[0], self.cache)
                self.assertIsNot(caches[1], self.finalize_cache)
                self.assertIsNot(caches[0], caches[1])
                if name in arm_caches:
                    self.assertIs(caches[0], arm_caches[name][0])
                    self.assertIs(caches[1], arm_caches[name][1])
                else:
                    arm_caches[name] = caches
                self.assertFalse(self.gather._sm107_swiglu_kernel_cls()().raster_along_m)
                self.assertFalse(self.finalize._sm107_finalize_kernel_cls()().raster_along_m)
            else:
                self.assertIs(self.gather._sm107_swiglu_kernel_cls, self.factory)
                self.assertIs(self.gather._gather_kernel_cache, self.cache)
            if not name.startswith("both_g"):
                self.assertIs(self.finalize._sm107_finalize_kernel_cls, self.finalize_factory)
                self.assertIs(self.finalize._finalize_kernel_cache, self.finalize_cache)
        self.assertIsNot(arm_caches["fc1_swizzle4"], arm_caches["fc1_swizzle8"])
        self.assertEqual(
            len({id(cache) for name, pair in arm_caches.items() if name.startswith("both_g") for cache in pair}),
            6,
        )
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

    def test_grid_cap_clips_to_hardware_and_problem(self):
        for cap in (128, 160, 192):
            self.v.set_variant(f"both_g{cap}")
            classes = (
                self.gather._sm107_swiglu_kernel_cls(),
                self.finalize._sm107_finalize_kernel_cls(),
            )
            for cls in classes:
                for shape in ((1, 1, 1), (5, 3, 1), (17, 24, 1), (2935, 24, 1)):
                    for max_active in (64, 160, 212):
                        for raster in (False, True):
                            old, _ = FakeStock._compute_grid(
                                shape, (128, 128, 256), (1, 1), max_active, raster
                            )
                            new, grid = cls._compute_grid(
                                shape, (128, 128, 256), (1, 1), max_active, raster
                            )
                            self.assertEqual(new.__dict__, old.__dict__)
                            self.assertEqual(grid, (1, 1, min(cap, max_active, math.prod(shape))))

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
