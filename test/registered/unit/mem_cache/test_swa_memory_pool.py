import argparse
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.utils import (
    get_kv_transfer_buf_infos,
    setup_state_kv_args,
    state_wire,
)
from sglang.srt.mem_cache.kv_cache_dtype import resolve_swa_kv_cache_dtype
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.pool_configurator import HybridSWAPoolConfigurator
from sglang.srt.runtime_context import create_context, use_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _pool(swa_dtype=None):
    return SWAKVPool(
        size=16,
        size_swa=8,
        page_size=4,
        dtype=torch.float8_e4m3fn,
        swa_dtype=swa_dtype,
        head_num=1,
        head_dim=32,
        swa_attention_layer_ids=[4, 5],
        full_attention_layer_ids=[6],
        device="cpu",
    )


def _config():
    return SimpleNamespace(
        kv_cache_dtype=torch.float8_e4m3fn,
        kv_cache_dtype_str="fp8_e4m3",
        is_draft_worker=False,
        is_hybrid_swa=True,
        use_mla_backend=False,
        is_hybrid_swa_compress=False,
    )


class TestSWAMemoryPool(CustomTestCase):
    def test_cli_and_draft(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        for value, expected in (
            (None, torch.float8_e4m3fn),
            ("auto", torch.float8_e4m3fn),
            ("bf16", torch.bfloat16),
        ):
            cli = [
                "--model-path",
                "dummy",
                "--attention-backend",
                "trtllm_mha",
                "--kv-cache-dtype",
                "fp8_e4m3",
            ]
            if value:
                cli.extend(["--swa-kv-cache-dtype", value])
            args = ServerArgs.from_cli_args(parser.parse_args(cli))
            with (
                self.subTest(value=value),
                use_context(create_context(args, role="scheduler")),
            ):
                config = _config()
                self.assertEqual(resolve_swa_kv_cache_dtype(config), expected)
                config.is_draft_worker = True
                self.assertEqual(
                    resolve_swa_kv_cache_dtype(config), config.kv_cache_dtype
                )

    def test_unsupported_split(self):
        for override in (
            dict(decode_attention_backend="fa3"),
            dict(prefill_attention_backend="fa3"),
            dict(enable_unified_memory=True),
            dict(kv_cache_dtype="mxfp8"),
        ):
            args = ServerArgs(
                model_path="dummy",
                attention_backend="trtllm_mha",
                swa_kv_cache_dtype="bf16",
                **override,
            )
            config = _config()
            config.kv_cache_dtype_str = override.get("kv_cache_dtype", "fp8_e4m3")
            with (
                self.subTest(**override),
                use_context(create_context(args, role="scheduler")),
                self.assertRaisesRegex(ValueError, "--swa-kv-cache-dtype"),
            ):
                resolve_swa_kv_cache_dtype(config)

    def test_layer_buffers(self):
        for override in (None, torch.bfloat16):
            pool = _pool(override)
            window = override or pool.dtype
            for layer, expected in ((4, window), (5, window), (6, torch.float8_e4m3fn)):
                self.assertEqual(pool.layer_kv_dtype(layer), expected)
                k, v = pool.get_kv_buffer(layer)
                self.assertEqual((k.dtype, v.dtype), (expected, expected))
            self.assertEqual(pool.get_contiguous_buf_infos()[2], [128] * 2)
            self.assertEqual(pool.get_state_buf_infos()[2], [128 * window.itemsize] * 4)

    def test_fused_query_dtype(self):
        from sglang.kernels.ops.layernorm import fused_qk_rope_kv_rows, fused_rmsnorm

        qkv = torch.empty((2, 1280), dtype=torch.bfloat16)
        weight = torch.ones(128, dtype=torch.bfloat16)
        scale = torch.ones(1)
        for producer, module, kernel in (
            (
                fused_qk_rope_kv_rows.fused_qk_rope_kv_rows,
                fused_qk_rope_kv_rows,
                "_qk_rope_kv_tok_kernel",
            ),
            (
                fused_rmsnorm.fused_qk_rmsnorm_rope_kv_from_qkv,
                fused_rmsnorm,
                "_fused_qk_rmsnorm_rope_kv_kernel",
            ),
        ):
            for dtype, quantize_q in (
                (torch.bfloat16, False),
                (torch.float8_e4m3fn, False),
                (torch.float8_e4m3fn, True),
            ):
                cache = torch.empty((4, 128), dtype=dtype)
                with patch.object(module, kernel) as launch:
                    q = producer(
                        qkv,
                        weight,
                        weight,
                        1e-5,
                        q_size=1024,
                        k_size=128,
                        head_dim=128,
                        k_cache=cache,
                        v_cache=torch.empty_like(cache),
                        cache_loc=torch.arange(2),
                        k_scale=scale,
                        v_scale=scale,
                        quantize_q=quantize_q,
                    )
                self.assertEqual(
                    q.dtype, torch.float8_e4m3fn if quantize_q else torch.bfloat16
                )
                call = launch.__getitem__.return_value
                call.assert_called_once()
                self.assertEqual(
                    call.call_args.kwargs["STORE_FP8_KV"], dtype == torch.float8_e4m3fn
                )
                self.assertEqual(call.call_args.kwargs["QUANTIZE_Q"], quantize_q)

    @patch("sglang.srt.disaggregation.common.conn.requests.get")
    def test_pd_registration_and_bootstrap(self, get):
        def register(pool):
            storage = StaticKVStorage(
                None, SimpleNamespace(state=None, get_kvcache=lambda: pool)
            )
            args = KVArgs()
            args.page_size = pool.page_size
            args.kv_cache_dtype_str = "fp8_e4m3"
            _, _, args.kv_item_lens = get_kv_transfer_buf_infos(storage)
            setup_state_kv_args(args, storage)
            self.assertEqual(args.kv_item_lens, [128] * 2)
            self.assertEqual(args.state_types, [StateType.SWA])
            return args

        same = register(_pool())
        split = register(_pool(torch.bfloat16))
        self.assertEqual(same.kv_cache_dtype_str, "fp8_e4m3")
        self.assertEqual(same.state_item_lens, [[128] * 4])
        self.assertEqual(split.state_item_lens, [[256] * 4])

        get.return_value.status_code = 200
        for prefill, decode, compatible in (
            (same, split, False),
            (split, same, False),
            (split, split, True),
            (None, same, True),
            (None, split, False),
        ):
            get.return_value.json.return_value = dict(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=1,
                page_size=decode.page_size,
                kv_cache_dtype=prefill.kv_cache_dtype_str if prefill else None,
                state_wire=state_wire(prefill) if prefill else None,
                follow_bootstrap_room=True,
            )
            mgr = CommonKVManager.__new__(CommonKVManager)
            mgr.kv_args = decode
            mgr.kv_cache_dtype_str = decode.kv_cache_dtype_str
            mgr.prefill_info_table = {}
            mgr.attn_tp_size = mgr.dcp_size = 1
            mgr._resolve_rank_mapping = MagicMock()
            if compatible:
                self.assertTrue(mgr.try_ensure_parallel_info("peer"))
            else:
                with self.assertRaisesRegex(RuntimeError, "--swa-kv-cache-dtype"):
                    mgr.try_ensure_parallel_info("peer")
                self.assertFalse(mgr.prefill_info_table)

    def test_window_memory_budget(self):
        args = ServerArgs(
            model_path="dummy",
            attention_backend="trtllm_mha",
            swa_kv_cache_dtype="bf16",
            swa_full_tokens_ratio=0.5,
        )
        config = _config()
        config.model_config = SimpleNamespace(
            attention_arch=AttentionArch.MHA,
            get_num_kv_heads=lambda tp: 1,
            get_swa_num_kv_heads=lambda tp: 1,
            head_dim=32,
            v_head_dim=32,
            swa_head_dim=32,
            swa_v_head_dim=32,
        )
        config.layer_info = SimpleNamespace(
            full_attention_layer_ids=[6], swa_attention_layer_ids=[4, 5]
        )
        config.spec_algorithm = SpeculativeAlgorithm.NONE
        config.fused_entry_bytes = lambda name: None
        config.target_window_sub_pool = lambda: None
        config.sliding_window_size = 2
        config.page_size = 4
        with use_context(create_context(args, role="scheduler")):
            config.swa_kv_cache_dtype = resolve_swa_kv_cache_dtype(config)
            sizing = HybridSWAPoolConfigurator(config)
            budget = 16 * 64 + 8 * 2 * 128
            sizes = sizing.calculate_pool_sizes(budget, config.page_size)
            self.assertEqual(sizes.full_max_total_num_tokens, 16)
            self.assertEqual(sizes.swa_max_total_num_tokens, 8)


if __name__ == "__main__":
    unittest.main()
