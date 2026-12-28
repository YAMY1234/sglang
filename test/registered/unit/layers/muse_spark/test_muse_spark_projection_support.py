"""Muse Spark projection dispatch and last-layer row selection."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.communication import muse_spark_all_gather as gather
from sglang.srt.distributed.device_communicators.symm_workspace import (
    WorkspaceLease,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.models import muse_spark as muse

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class TestMuseSparkProjectionSupport(CustomTestCase):
    def setUp(self):
        self.comm = Mock(spec=WorkspaceLease)
        self.comm.world_size = 8
        self.comm.has_multicast = True
        self.comm.request = SimpleNamespace(push_slot_bytes=512 * 8192 * 2)

    def supported(self, m=16, n=4096, capability=(10, 0), *, x=None, weight=None):
        x = torch.empty(m, 64, dtype=torch.bfloat16) if x is None else x
        weight = torch.empty(n, 64, dtype=torch.bfloat16) if weight is None else weight
        with (
            patch.object(torch.cuda, "get_device_capability", return_value=capability),
            patch.object(gather, "current_arch") as arch,
        ):
            arch.return_value.is_sm.side_effect = lambda *sm: sm == capability
            return gather.gemm_ag_supported(self.comm, x, weight)

    def test_b200_tp8_token_and_output_boundaries(self):
        for n in (4096, 8192):
            for m in (9, 16, 128):
                with self.subTest(m=m, n=n):
                    self.assertTrue(self.supported(m, n))
            self.assertFalse(self.supported(129, n))
        self.assertFalse(self.supported(16, 2048))
        self.assertFalse(self.supported(0))

    def test_existing_hardware_and_small_projection_paths(self):
        for tp in (4, 8):
            self.comm.world_size = tp
            self.assertTrue(self.supported(512, capability=(10, 3)))
            self.assertFalse(self.supported(513, capability=(10, 3)))
        for tp in (2, 4):
            self.comm.world_size = tp
            self.assertFalse(self.supported(9))
            self.assertTrue(self.supported(8))
        self.comm.world_size = 8
        for capability in ((10, 1), (12, 0)):  # SM90 has its own Hopper path
            self.assertFalse(self.supported(9, capability=capability))

    def test_dtype_shape_and_layout_fallbacks(self):
        self.assertFalse(self.supported(x=torch.empty(16, 64, dtype=torch.float16)))
        self.assertFalse(self.supported(weight=torch.empty(4096, 64)))
        self.assertFalse(self.supported(x=torch.empty(1, 16, 64, dtype=torch.bfloat16)))
        self.assertFalse(
            self.supported(weight=torch.empty(4096, 32, dtype=torch.bfloat16))
        )
        weight = torch.empty(64, 4096, dtype=torch.bfloat16).T
        self.assertFalse(self.supported(weight=weight))

    def test_communicator_and_workspace_fallbacks(self):
        with patch.object(self, "comm", None):
            self.assertFalse(self.supported())
        with patch.object(self.comm, "has_multicast", False):
            self.assertFalse(self.supported())
        with patch.object(self.comm, "world_size", 1):
            self.assertFalse(self.supported())
        with patch.object(self.comm.request, "push_slot_bytes", 16 * 4096 * 2 - 1):
            self.assertFalse(self.supported())


class TestMuseSparkLastRows(CustomTestCase):
    def test_pipeline_rows_and_fallbacks(self):
        # Two requests finish together. A third contributes a non-final chunk.
        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            extend_seq_lens=torch.tensor([3, 2, 4]),
            extend_seq_lens_cpu=[3, 2, 4],
            extend_logprob_start_lens_cpu=[3, 2, 4],
            return_logprob=True,
            token_indices_to_pool=None,
            multi_item_delimiter_indices=None,
        )
        x = torch.arange(18).view(9, 2).float()
        rows = [2, 4, 8]

        def layer(pos, stream, attn, batch, rows=None):
            out = stream + 1 if rows is None else stream[rows] + 1
            return out, out

        block = Mock(side_effect=layer)
        block.self_attn_input_norm = lambda x: x
        model = SimpleNamespace(
            operator_dtype=x.dtype,
            residual_dtype=x.dtype,
            config=SimpleNamespace(hidden_size=2),
            embed_norm=None,
            hopper_kernels=False,
            norm=lambda t: t,
            layers=[block] * 8,
            layers_to_capture=[0, 2, 4, 6],
            rows_out=None,
        )
        model._logits_rows = lambda batch: muse.MuseSpark1xModel._logits_rows(
            model, batch
        )

        def run(world, enabled):
            proxy = None
            with patch.object(muse, "_PP_LAST_ROWS", enabled):
                for rank in range(world):
                    model.pp_group = SimpleNamespace(
                        world_size=world,
                        is_first_rank=rank == 0,
                        is_last_rank=rank == world - 1,
                    )
                    model.pp_first_layer, model.end_layer = muse.get_pp_indices(
                        8, rank, world
                    )
                    proxy = muse.MuseSpark1xModel.forward(
                        model, None, None, fb, input_embeds=x, pp_proxy_tensors=proxy
                    )
            return proxy

        with (
            published_topology(disable_overlap_schedule=True),
            patch.object(muse.glue, "_capturing", return_value=False),
            patch.object(muse, "pp_entry_norm", side_effect=lambda h, *args: (h, h)),
        ):
            ref, taps = run(1, True)
            full, _ = run(4, False)
            self.assertIsNone(model.rows_out)
            torch.testing.assert_close(full, ref)
            kept, aux = run(4, True)
            torch.testing.assert_close(kept, ref[rows])
            torch.testing.assert_close(aux, taps)
            self.assertEqual(model.rows_out[0].tolist(), rows)
            self.assertIs(model.rows_out[1], kept)
            fb.extend_logprob_start_lens_cpu[1] = 0
            torch.testing.assert_close(run(4, True)[0], ref)
            self.assertIsNone(model.rows_out)
            fb.return_logprob = False
            fb.capture_hidden_mode = CaptureHiddenMode.LAST
            torch.testing.assert_close(run(4, True)[0], ref)
            model.layers_to_capture.append(7)
            fb.capture_hidden_mode = CaptureHiddenMode.FULL
            torch.testing.assert_close(run(4, True)[0], ref)
            model.layers_to_capture = []
            torch.testing.assert_close(run(4, True), ref)

    def test_cached_and_split_prompts(self):
        # Slots 1..6 and 7..12 hold two requests. Slot 1 starts cached.
        torch.manual_seed(1)
        x = torch.randn(12, 8, dtype=torch.bfloat16)
        weight = torch.randn(24, 8, dtype=x.dtype)
        cache = torch.zeros(2, 14, 4, dtype=torch.float8_e4m3fn)
        ref = torch.zeros_like(cache)
        cache[:, 1] = ref[:, 1] = torch.randn(2, 4)
        layer = SimpleNamespace(
            q_size=8,
            kv_size=4,
            use_rope=False,
            qkv_proj=SimpleNamespace(weight=weight),
            _kv_norm=muse.FusedQKNorm(
                head_dim=4, num_q_heads=0, num_kv_heads=1, eps=1e-5
            ),
            _q_norm=muse.FusedQKNorm(
                head_dim=4, num_q_heads=2, num_kv_heads=0, eps=1e-5
            ),
            attn=SimpleNamespace(
                layer_id=61,
                tp_q_head_num=2,
                tp_k_head_num=1,
                tp_v_head_num=1,
                head_dim=4,
                scaling=0.5,
                sliding_window_size=-1,
            ),
            _fused_o_norm_gate=lambda out, gate: out + gate,
            o_proj=lambda y: (y, None),
        )
        norm = muse.FusedQKNorm(head_dim=4, num_q_heads=2, num_kv_heads=1, eps=1e-5)
        backend = object.__new__(muse.TRTLLMHAAttnBackend)
        backend.is_xqa_impl = False
        backend.is_nvfp4_kvcache = backend.decode_uses_native_fp4 = False
        backend.data_type, backend.q_data_type = cache.dtype, x.dtype
        backend.page_size = 1
        backend.token_to_kv_pool = Mock()
        backend.kv_layers.read.return_value.kv.return_value = tuple(cache)
        table = torch.arange(1, 13).view(2, 6)

        def check_chunk(slots, lens, ends):
            loc = torch.tensor(slots)
            batch = SimpleNamespace(seq_lens=torch.tensor(lens))
            backend.forward_metadata = SimpleNamespace(
                cache_seqlens_int32=batch.seq_lens.int(),
                page_table=table[: len(lens)],
                swa_page_table=None,
            )
            hidden = x[loc - 1]
            qkv = hidden @ weight.T
            q, _ = norm.forward_native(qkv, kv_store=(*ref, loc))

            def decode(query, kv, pages, lengths, **kwargs):
                self.assertEqual(lengths.tolist(), lens)
                self.assertEqual(kwargs["window_left"], -1)
                torch.testing.assert_close(query.flatten(1).float(), q.float()[ends])
                torch.testing.assert_close(
                    cache.view(torch.uint8), ref.view(torch.uint8)
                )
                for i, n in enumerate(lens):
                    for cache_view, expected in zip(kv, ref):
                        torch.testing.assert_close(
                            cache_view.float()[pages[i, :n]].reshape(n, 4),
                            expected.float()[6 * i + 1 : 6 * i + 1 + n],
                        )
                return query.to(x.dtype)

            backend._run_fixed_q_len_decode = decode
            with (
                patch.object(muse, "get_attn_backend", return_value=backend),
                patch.object(
                    muse.FusedQKNorm, "forward", muse.FusedQKNorm.forward_native
                ),
            ):
                out = muse.MuseSpark1xAttention._forward_last_rows(
                    layer, None, hidden, batch, torch.tensor(ends), (*cache, loc)
                )
            torch.testing.assert_close(out, q.to(x.dtype)[ends] + qkv[ends, -8:])

        # Request 0 continues into the second batch, where both requests end.
        check_chunk([2, 3], [3], [1])
        check_chunk([4, 5, 6, 7, 8], [6, 2], [2, 4])


if __name__ == "__main__":
    unittest.main()
