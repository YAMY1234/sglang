"""A fixed snapshot budget must not consume native active state capacity."""

import unittest
from types import SimpleNamespace

from sglang.srt import runtime_context as rc
from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.runtime_context import get_schedule
from sglang.test.ci.ci_register import register_cpu_ci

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
            with (
                envs.SGLANG_KDA_SNAPSHOT_CAPACITY.override(capacity),
                rc.get_context().override_server_args(
                    disable_radix_cache=True,
                    max_mamba_cache_size=3,
                    max_running_requests=3,
                    enable_linear_replayssm_spec=False,
                    enable_unified_memory=False,
                ),
            ):
                result = KVCacheConfigurator._handle_max_mamba_cache(fake, 1.0)
                self.assertEqual(get_schedule().max_mamba_cache_size, 3)
                return result

        self.assertEqual((remaining(0) - remaining(2)) * (1 << 30), 8 << 20)


if __name__ == "__main__":
    unittest.main()
