"""CPU checks for Ergo sequence-parallel prefill."""

import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention import trtllm_mha_backend as mha
from sglang.srt.layers.attention.ergo_q16b import kwiden
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.models import ergo

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _batch(lengths, **changes):
    batch = NS(
        forward_mode=ForwardMode.EXTEND,
        _original_forward_mode=None,
        is_prefill_only=False,
        return_pooled_hidden_states=False,
        return_logprob=True,
        extend_seq_lens_cpu=lengths,
        extend_seq_lens=torch.tensor(lengths, dtype=torch.int32),
        extend_logprob_start_lens_cpu=lengths,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        token_indices_to_pool=None,
        multi_item_delimiter_indices=None,
        _attn_output=None,
    )
    vars(batch).update(changes)
    return batch


class TestErgoPrefill(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.processor = NS(keep_last_hidden_states=False, return_full_logits=False)
        self.backend = NS(_q16b_layers={63})
        self.features = NS(enable_return_routed_experts=False)
        self.model = NS(is_embedding=False)
        self.obs = NS(forward_hooks=None, debug_tensor_dump_output_folder=None)
        self.enterContext(
            patch.multiple(
                ergo,
                _PREFILL_QK_ROPE_KV=5,
                get_attn_backend=lambda: self.backend,
                get_model=lambda: self.model,
                get_exec=lambda: NS(features=self.features),
                get_observability=lambda: self.obs,
            )
        )

    def rows(self, batch, captures=(1, 16, 31, 46, 61)):
        return ergo._last_token_rows(batch, self.processor, captures, 63)

    def test_sharding_gate(self):
        group = NS(world_size=4, rank_in_group=0)
        with (
            patch.multiple(
                ergo,
                _PREFILL_SEQ_PARALLEL=True,
                _PREFILL_SEQ_PARALLEL_MIN_TOKENS=2048,
                use_ergo_jit_megamoe=lambda: False,
                use_ergo_mega_moe=lambda: False,
                get_multimem_plane=lambda size: None,
                get_parallel=lambda: NS(attn_tp_size=4, attn_tp_group=group),
                is_dp_attention_enabled=lambda: False,
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            for mode in ForwardMode:
                shard = ergo._prefill_seq_shard(
                    _batch([2048], forward_mode=mode), 2048, 2
                )
                self.assertEqual(shard is not None, mode == ForwardMode.EXTEND)
            self.assertIsNone(ergo._prefill_seq_shard(_batch([2047]), 2047, 2))
            for module, name in (
                (torch.cuda, "is_current_stream_capturing"),
                (ergo, "is_dp_attention_enabled"),
                (ergo, "is_in_breakable_cuda_graph"),
                (ergo, "is_in_tc_piecewise_cuda_graph"),
            ):
                with patch.object(module, name, return_value=True):
                    self.assertIsNone(ergo._prefill_seq_shard(_batch([2048]), 2048, 2))

    def test_readers(self):
        lengths = [5, 1]
        for changes in (
            {"extend_logprob_start_lens_cpu": [3, 1]},
            {"is_prefill_only": True, "token_indices_to_pool": [[2]]},
            {"is_prefill_only": True, "multi_item_delimiter_indices": [[3]]},
            {"return_pooled_hidden_states": True},
            {"_original_forward_mode": ForwardMode.IDLE},
            {"_attn_output": torch.empty(6, 2)},
        ):
            with self.subTest(changes=changes):
                self.assertIsNone(self.rows(_batch(lengths, **changes)))
        batch = _batch(lengths)
        for obj, name, value in (
            (self.processor, "keep_last_hidden_states", True),
            (self.processor, "return_full_logits", True),
            (self.features, "enable_return_routed_experts", True),
            (self.model, "is_embedding", True),
            (self.obs, "forward_hooks", [{}]),
            (self.obs, "debug_tensor_dump_output_folder", "dump"),
            (self.backend, "_q16b_layers", {61}),
        ):
            with self.subTest(name=name), patch.object(obj, name, value):
                self.assertIsNone(self.rows(batch))
        self.assertIsNone(self.rows(batch, (1, 63)))
        self.assertIsNone(self.rows(batch, ()))
        self.assertIsNone(ergo._last_token_rows(batch, None, (1,), 63))
        for mode in (CaptureHiddenMode.NULL, CaptureHiddenMode.LAST):
            batch.capture_hidden_mode = mode
            self.assertEqual(self.rows(batch, ()).tolist(), [4, 5])

    def test_chunk_boundaries_and_residuals(self):
        # Each pass starts at zero even when the earlier chunk is in KV.
        for lengths, expected in (
            ([32768], [32767]),
            ([27232, 1, 1], [27231, 27232, 27233]),
            ([1, 4, 3, 1], [0, 4, 7, 8]),
        ):
            batch = _batch(lengths)
            ends = self.rows(batch)
            self.assertEqual(ends.tolist(), expected)
            n = sum(lengths)
            full = torch.arange(n * 2, dtype=torch.float32).reshape(n, 2)
            parts = []
            for rank in range(4):
                group = NS(world_size=4, rank_in_group=rank, all_reduce=lambda x: x)
                shard = ergo._SeqShard(n, group, hidden_size=2)
                shard.last_rows = ends
                parts.append(shard.last_residuals(shard.shard(full)))
            reduced = torch.stack(parts).sum(0)
            torch.testing.assert_close(reduced, full[expected])
            restored, aux = shard.gather_outputs(reduced, [])
            self.assertIsNone(aux)
            torch.testing.assert_close(restored[expected], full[expected])

    def test_owned_embeddings(self):
        table = torch.tensor([[-0.0, 1.0001], [2.2, -3.3], [4.4, 5.5], [6.6, -7.7]])
        ids = torch.tensor([3, 0, 1, 2, 0, 3, 1, 2, 0], dtype=torch.int32)
        for rank in range(4):
            group = NS(world_size=4, rank_in_group=rank)
            group.all_gather_into_tensor = lambda out, local: out.copy_(table)
            model = NS(tok_embeddings=NS(weight=table[rank : rank + 1].clone()))
            with (
                ergo.envs.SGLANG_ERGO_P_EMBED_OWN_ROWS.override(True),
                patch.multiple(
                    ergo,
                    _PREFILL_SEQ_PARALLEL=True,
                    _P_DENSE_MXFP8=False,
                    _P_WO_A2A_BF16=False,
                    is_dp_attention_enabled=lambda: False,
                    get_parallel=lambda group=group: NS(tp_group=group, attn_tp_size=4),
                ),
            ):
                ergo.ErgoForCausalLM.post_load_weights(
                    NS(model=model, modules=lambda: ())
                )
            self.assertEqual(
                model.tok_embeddings.weight.data_ptr(),
                model.prefill_embeddings[rank].data_ptr(),
            )
            shard = ergo._SeqShard(len(ids), group, hidden_size=2)
            actual = shard.embed_rows(ids, model.prefill_embeddings)
            expected = shard.shard(table[ids] + 0.0)
            self.assertTrue(
                torch.equal(actual.view(torch.int32), expected.view(torch.int32))
            )

    def test_shared_mxout(self):
        weight = torch.empty(8192, 8192, device="meta", dtype=torch.float8_e4m3fn)
        up = NS(weight=weight, mxfp8_weight_scale=object())
        down = NS(quant_method=ergo._ErgoMxfp8LinearMethod())
        ff = NS(
            prefill_shared_up=None,
            shard_shared_expert=False,
            shared_up_proj=up,
            shared_down_proj=down,
            allreduce_ep=False,
            use_mega_moe=False,
            _routed_experts=lambda x: x,
        )
        packed = (object(), object())
        module = "sglang.kernels.ops.gemm.mxfp8_gemm_relu2"

        def fused(q, sf, w, ws):
            self.assertIs(w, weight)
            self.assertIs(ws, up.mxfp8_weight_scale)
            return packed

        with (
            patch.dict(sys.modules, {module: NS(mxfp8_gemm_relu2=fused)}),
            patch.multiple(
                ergo,
                _P_DENSE_MXFP8_FUSED=True,
                _mxfp8_gemm=lambda q, scale, layer: (q, scale, layer),
                relu2_mxfp8=lambda x: (x, None),
            ),
        ):
            for enabled, n in ((False, 8192), (True, 8191), (True, 8192)):
                shard = NS(num_real_rows=n, pad_rows=lambda x: x)
                rows = (weight[:n], object())
                with patch.object(ergo, "_P_SHARED_MXOUT", enabled):
                    shared, routed = ergo.ErgoMoEFeedForward.seq_parallel_parts(
                        ff, weight, shard, rows
                    )
                expected = packed if enabled and n == 8192 else ((*rows, up), None)
                self.assertEqual(shared, (*expected, down))
                self.assertEqual(routed.shape[0], n)

    def test_mixed_tail_context(self):
        # Simulate the prefix-only page list cached by an earlier global layer.
        md = mha.TRTLLMMHAMetadata(
            cache_seqlens_int32=torch.tensor([68, 129], dtype=torch.int32),
            cu_seqlens_k=torch.tensor([0, 68, 197], dtype=torch.int32),
            mixed_prefill_reqs=1,
            mixed_prefill_tokens=4,
            q16b_page_ids=torch.tensor([2, 0, -1], dtype=torch.int32),
        )
        table = torch.tensor([[2, 0, 0], [2, 4, 3]], dtype=torch.int32)
        kv = torch.empty(5 * 64, 2, 128, dtype=torch.float8_e4m3fn)
        backend = NS(
            forward_metadata=md,
            _q16b_layers={63},
            _bf16_q=True,
            _bqv=None,
            use_fmha_v2=False,
            page_size=64,
            q_data_type=torch.bfloat16,
            kv_layers=NS(read=lambda layer: NS(kv=lambda: (kv, kv))),
            _forward_extend_uses_native_fp4=lambda batch: False,
            _should_use_fused_fp8_path=lambda *args: False,
            _reshape_paged_kv_cache=lambda *args: (kv, kv),
            _get_bmm_scales=lambda *args: (0.125, 0.5),
            _get_layer_page_table=lambda *args: table,
            layer_kv_dtype=lambda layer: kv.dtype,
        )
        layer = NS(
            layer_id=63,
            tp_q_head_num=16,
            tp_k_head_num=2,
            tp_v_head_num=2,
            head_dim=128,
            attn_type=mha.AttentionType.DECODER,
            sliding_window_size=-1,
        )
        batch = _batch([4, 1])
        qkv = torch.randn(5, 2560, dtype=torch.bfloat16)
        shard = NS(
            num_tokens=5, last_rows=self.rows(batch), gather_linear=lambda *a: qkv
        )

        def store(rows, positions, batch):
            torch.testing.assert_close(rows, qkv)
            return rows[:, :2048].contiguous()

        def attend(q, k, v, batch, **kwargs):
            self.assertFalse(kwargs["save_kv_cache"])
            return mha.TRTLLMHAAttnBackend.forward_extend(
                backend, q, k, v, layer, batch, **kwargs
            )

        attention = NS(
            wqkv=NS(q_proj_shard_size=2048, kv_proj_shard_size=256),
            _prefill_norm_rope_store_kv=store,
            attn=attend,
            wo=lambda x: (x, None),
        )

        def context(query, k, v, pages, cu_q, cu_k, max_q, scale1, scale2, out, ids):
            self.assertEqual(cu_q.tolist(), [0, 1, 2])
            self.assertEqual(cu_q.dtype, torch.int32)
            self.assertEqual((max_q, scale1, scale2), (1, 0.125, 0.5))
            self.assertIs(cu_k, md.cu_seqlens_k)
            self.assertIs(pages, table)
            if kwiden._COMPACT:
                self.assertEqual(ids[0].item(), 4)
                self.assertEqual(sorted(ids[1:5].tolist()), [0, 2, 3, 4])
            else:
                self.assertEqual(ids.tolist(), [2, 0, -1, 2, 4, 3])
            return out.copy_(query)

        with patch.multiple(
            mha,
            create=True,
            is_cp_active=lambda batch: False,
            kwiden=kwiden,
            q16b=NS(run=context),
        ):
            result = ergo.ErgoAttention.forward(
                attention, None, positions=None, forward_batch=batch, seq_shard=shard
            )
        torch.testing.assert_close(result, qkv[[3, 4], :2048])


if __name__ == "__main__":
    unittest.main()
