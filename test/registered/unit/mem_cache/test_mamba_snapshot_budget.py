"""A fixed snapshot budget must not consume native active state capacity.

Execute the actual sizing method without importing the GPU runtime: this test
only needs configuration accessors and checks the separate persistent budget.
"""

import __future__
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[4]


def source_function(path, name, namespace, *, owner=None):
    path = REPO / path
    tree = ast.parse(path.read_text(), filename=str(path))
    body = tree.body
    if owner is not None:
        body = next(
            node.body
            for node in body
            if isinstance(node, ast.ClassDef) and node.name == owner
        )
    function = next(
        node
        for node in body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    module = ast.Module(body=[function], type_ignores=[])
    exec(
        compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag),
        namespace,
    )
    return namespace[name]


register_cpu_ci = source_function(
    "python/sglang/test/ci/ci_register.py", "register_cpu_ci", {}
)
register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestMambaSnapshotBudget(unittest.TestCase):
    def test_persistent_budget_deducted_once_without_resizing_native_pool(self):
        params = SimpleNamespace(layers=[0, 1, 2, 3], mamba_cache_per_req=4 << 20)
        fake = SimpleNamespace(
            mambaish_config=SimpleNamespace(mamba2_cache_params=params),
            extra_mamba_cache_bytes_per_req=0,
            fused_entry_bytes=lambda name: None,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            attn_dp_size=1,
            pp_size=1,
            hybrid_kda_config=object(),
            model_config=SimpleNamespace(num_hidden_layers=4),
        )

        def remaining(capacity):
            schedule = SimpleNamespace(max_mamba_cache_size=3, max_running_requests=3)
            memory = SimpleNamespace(
                disable_radix_cache=True, enable_unified_memory=False
            )
            execution = SimpleNamespace(
                mamba=SimpleNamespace(enable_linear_replayssm_spec=False)
            )
            overrides = []

            def override(scope, **values):
                overrides.append((scope, values))
                vars(schedule).update(values)

            namespace = {
                "envs": SimpleNamespace(
                    SGLANG_KDA_SNAPSHOT_CAPACITY=SimpleNamespace(get=lambda: capacity)
                ),
                "get_schedule": lambda: schedule,
                "get_memory": lambda: memory,
                "get_exec": lambda: execution,
                "get_context": lambda: SimpleNamespace(override=override),
            }
            handle_max_mamba_cache = source_function(
                "python/sglang/srt/mem_cache/kv_cache_configurator.py",
                "_handle_max_mamba_cache",
                namespace,
                owner="KVCacheConfigurator",
            )
            result = handle_max_mamba_cache(fake, 1.0)
            self.assertEqual(schedule.max_mamba_cache_size, 3)
            self.assertEqual(
                overrides,
                [("mamba_pool.per_dp_shard", {"max_mamba_cache_size": 3})],
            )
            return result

        self.assertEqual((remaining(0) - remaining(2)) * (1 << 30), 8 << 20)


if __name__ == "__main__":
    unittest.main()
