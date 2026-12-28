import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.models import glm4_moe
from sglang.srt.models.deepseek_common.glm_fp8_dense import quantize_weight
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


def linear(n=128):
    return ReplicatedLinear(128, n, bias=False, params_dtype=torch.bfloat16)


def block(shared):
    layer = nn.Module()
    layer.input_layernorm = RMSNorm(128, weight_dtype=torch.bfloat16)
    layer.post_attention_layernorm = RMSNorm(128, weight_dtype=torch.bfloat16)
    attn = layer.self_attn = nn.Module()
    attn.q_b_proj = linear()
    attn.o_proj = linear()
    attn.fused_qkv_a_proj_with_mqa = linear(2624)
    attn.kv_b_proj = linear()
    attn.indexer = nn.Module()
    attn.indexer.q_b_proj = linear()
    mlp = layer.mlp = nn.Module()
    if shared:
        mlp.gate = linear()
        mlp.experts = linear()
        mlp.shared_experts = nn.Module()
        mlp = mlp.shared_experts
    mlp.gate_up_proj = linear()
    mlp.down_proj = linear()
    return layer


class TestGlmFp8Dense(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(
            layers={2: block(False), 3: block(True), 78: block(True)},
            start_layer=2,
            end_layer=4,
            pp_group=SimpleNamespace(rank_in_group=0),
        )
        for layer in self.model.layers.values():
            for p in layer.parameters():
                p.data.normal_()
        self.logger = Mock()
        self.before = {
            (i, name): (weakref.ref(p), p.shape, p.detach().clone())
            for i, layer in self.model.layers.items()
            for name, p in layer.named_parameters()
        }

    def check_selection(self, selection, targets, mode="prefill"):
        with (
            patch.object(glm4_moe, "_GLM_P_FP8_DENSE", selection),
            patch.object(
                glm4_moe,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode=mode),
            ),
            patch.object(
                glm4_moe, "precompile_sm107_splitk_tactics", return_value=False
            ),
            patch.object(glm4_moe, "logger", self.logger),
            patch(
                "sglang.kernels.ops.gemm.glm_fp8_dense.GlmFp8Linear",
                return_value=object(),
            ),
        ):
            glm4_moe.GlmMoeDsaForCausalLM.precompile_kernels_after_loading(self)
        for i, layer in self.model.layers.items():
            for name, p in layer.named_parameters():
                ref, shape, data = self.before[i, name]
                self.assertEqual(p.shape, shape)
                if i < 78 and name.removesuffix(".weight") in targets:
                    self.assertIsNone(ref())
                    self.assertEqual(p.dtype, torch.float8_e4m3fn)
                    self.assertFalse(p.requires_grad)
                else:
                    self.assertIs(ref(), p)
                    self.assertTrue(torch.equal(data, p))
        if selection and mode == "prefill":
            self.logger.info.assert_called_once()
        else:
            self.logger.info.assert_not_called()

    def test_all(self):
        self.check_selection(
            "all",
            {
                "self_attn.q_b_proj",
                "self_attn.o_proj",
                "self_attn.fused_qkv_a_proj_with_mqa",
                "mlp.gate_up_proj",
                "mlp.down_proj",
                "mlp.shared_experts.gate_up_proj",
                "mlp.shared_experts.down_proj",
            },
        )
        self.assertEqual(self.logger.info.call_args.args[2], 10)
        dense, shared = self.model.layers[2], self.model.layers[3]
        self.assertIs(
            dense.input_layernorm._quant_linear,
            dense.self_attn.fused_qkv_a_proj_with_mqa,
        )
        self.assertIs(
            dense.post_attention_layernorm._quant_linear, dense.mlp.gate_up_proj
        )
        self.assertIs(
            shared.post_attention_layernorm._quant_linear,
            shared.mlp.shared_experts.gate_up_proj,
        )

    def test_attn(self):
        self.check_selection(
            "q_b_proj, o_proj", {"self_attn.q_b_proj", "self_attn.o_proj"}
        )

    def test_unset(self):
        self.check_selection("", set())

    def test_decode(self):
        self.check_selection("all", set(), mode="decode")

    def test_draft_only(self):
        self.model.start_layer = 78
        self.model.end_layer = 79
        self.check_selection("all", set())

    def test_mx_layout_and_tail(self):
        w = torch.ones(192, 256, dtype=torch.bfloat16)
        w[:, 128:] *= 2
        w[128:] *= 4
        q, sf = quantize_weight(w)
        self.assertEqual(q.shape, w.shape)
        exp = sf.view(2, 2, 128, 4)
        self.assertEqual(exp[:, :, 0, 0].tolist(), [[119, 120], [121, 122]])
        self.assertTrue((exp == exp[:, :, :1, :1]).all())
        self.assertTrue((q.float() == 256).all())
