"""CPU-only: the PD decode KV budget charges exactly the mamba state and the
req_to_token rows the decode req pool allocates.

HybridMambaDecodeReqToTokenPool raises its mamba pool to one slot per running
plus pre-allocated (transfer) request, and with SGLANG_K31_KDA_KFLOW the pool
skips the KDA ring while KDAAttnBackend._kflow_alloc allocates KdaFlow records
per slot. The budget (_handle_max_mamba_cache) must charge those same slots and
bytes, so the KV pool is sized from what is really left. The req_to_token rows
(running + pre-allocated + padding) are charged by decode_req_to_token_bytes.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt import runtime_context as rc
from sglang.srt.configs.mamba_utils import (
    KimiLinearCacheParams,
    KimiLinearStateShape,
    Mamba2StateDType,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

DP = 4
Q = 6
GB = 1 << 30
REST_GB = 1000.0
CTX = 1000


def _params():
    return KimiLinearCacheParams(
        dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32),
        layers=[0, 1, 2],
        shape=KimiLinearStateShape.create(
            tp_world_size=4, num_heads=8, head_dim=16, conv_kernel_size=4
        ),
    )


def _charged_bytes(params) -> int:
    fake = SimpleNamespace(
        mambaish_config=SimpleNamespace(mamba2_cache_params=params),
        pp_size=1,
        attn_dp_size=DP,
        spec_algorithm=SimpleNamespace(is_none=lambda: False),
        hybrid_gdn_config=None,
        hybrid_kda_config=object(),
        extra_mamba_cache_bytes_per_req=0,
        fused_entry_bytes=lambda name: None,
        _calculate_mamba_ratio=lambda: 1,
    )
    for name in ("_decode_mamba_slots_needed", "_decode_pool_requests"):
        setattr(fake, name, getattr(KVCacheConfigurator, name).__get__(fake))
    left = KVCacheConfigurator._handle_max_mamba_cache(fake, REST_GB)
    return round((REST_GB - left) * GB)


def _configurator(params):
    fake = SimpleNamespace(
        mambaish_config=SimpleNamespace(mamba2_cache_params=params),
        model_config=SimpleNamespace(context_len=CTX),
        device="cpu",
        layer_info=SimpleNamespace(start_layer=0),
        attn_dp_size=DP,
        hybrid_gdn_config=None,
        hybrid_kda_config=object(),
        _get_mamba_layer_ids_for_req_pool=lambda: params.layers,
        _get_ple_req_pool_kwargs=lambda: {},
    )
    for name in ("_build_hybrid_mamba_decode_req_pool", "_decode_pool_requests"):
        setattr(fake, name, getattr(KVCacheConfigurator, name).__get__(fake))
    return fake


def _allocated(params, cap: int):
    from sglang.srt.layers.attention.linear import kda_backend

    fake = _configurator(params)
    with mock.patch.object(MambaPool, "_warmup_fused_copy_slot_kernel", lambda self: None):
        pool = KVCacheConfigurator._build_req_to_token_pool(fake, max_num_reqs=cap)
    charged_rows = KVCacheConfigurator.decode_req_to_token_bytes(
        fake, fake._decode_pool_requests()
    )
    rows = (pool.req_to_token.shape[0], charged_rows, pool.req_to_token.nbytes)
    mp = pool.mamba_pool
    backend = SimpleNamespace()
    with mock.patch.object(kda_backend, "rank0_log", lambda *a, **k: None):
        kda_backend.KDAAttnBackend._kflow_alloc(backend, mp, Q)
    kflow = (*backend.kflow_records, backend.kflow_accepted, backend.kflow_staged)
    kflow_bytes = sum(t.numel() * t.element_size() for t in kflow)
    return mp.mamba_cache.temporal.shape[1], round(mp.mem_usage * GB) + kflow_bytes, rows


class TestDecodeMambaBudget(unittest.TestCase):
    def _check(self, cap: int, extra: int, window: int = 10):
        args = dict(
            disaggregation_mode="decode",
            disaggregation_decode_extra_slots=extra,
            max_running_requests=DP * cap,
            disable_radix_cache=True,
            disable_overlap_schedule=False,
            mamba_radix_cache_strategy="no_buffer",
            enable_linear_replayssm_spec=True,
            linear_replayssm_cache_len=8,
            speculative_algorithm="DFLASH",
            speculative_num_draft_tokens=Q,
            page_size=64,
        )
        # The served KDA layout: dim-first conv window, standard conv wire, KdaFlow.
        with envs.SGLANG_K31_KDA_KFLOW.override(True), envs.SGLANG_K31_KDA_CONV_DS_WINDOW.override(
            window
        ), envs.SGLANG_K31_KDA_CONV_STD_WIRE.override(True), envs.SGLANG_OPT_KDA_PENDING_FOLD.override(
            True
        ), rc.get_context().override_server_args(**args):
            params = _params()
            charged = _charged_bytes(params)
            charged_slots = rc.get_schedule().max_mamba_cache_size + 1
            slots, allocated, (rows, charged_rows, row_bytes) = _allocated(params, cap)
        # One slot (and one req_to_token row) per running and pre-allocated request,
        # plus the padding slot.
        self.assertEqual(slots, cap + extra + 1)
        self.assertEqual(charged_slots, slots)
        self.assertEqual(charged, allocated)
        self.assertEqual(rows, cap + extra + 1)
        self.assertEqual(charged_rows, row_bytes)
        return slots, charged

    def test_cap120_extra56(self):
        self._check(120, 56)

    def test_cap128_extra40(self):
        self._check(128, 40)

    def test_window_q_plus_2(self):
        # KdaFlow needs W >= q + 2: W 8 at q 6 frees two BF16 window columns per channel, slot and layer.
        slots, charged10 = self._check(120, 56)
        _, charged8 = self._check(120, 56, window=Q + 2)
        conv_dim = 3 * 8 * 16 // 4  # q, k, v channels per rank of _params()
        self.assertEqual(charged10 - charged8, slots * 3 * conv_dim * 2 * 2)


if __name__ == "__main__":
    unittest.main()
