"""Pipeline-stage embedding ownership for DeepSeek/GLM NextN, and the FFN
handoff of a stage's last layer to the next stage (SGLANG_PP_FFN_HANDOFF_STAGES)."""

import contextlib
import os
import sys
import unittest
import zlib
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from sglang.srt.configs.model_config import dsa_layer_skips_topk
from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary import PLAIN_ADD, SumGroup
from sglang.srt.layers.layer_boundary.output import DeferredFinalize
from sglang.srt.layers.layer_boundary.residual import stream as residual_stream
from sglang.srt.layers.layer_boundary.residual.stream import OwedOutput
from sglang.srt.layers.utils import layer_list
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v2
from sglang.srt.models.deepseek_common import deepseek_weight_loader
from sglang.srt.models.deepseek_v2 import (
    DeepseekV2Model,
    pp_ffn_handoff_layers,
    pp_stage_needs_embedding,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _pp_group(*, rank: int, size: int) -> SimpleNamespace:
    return SimpleNamespace(is_first_rank=rank == 0, is_last_rank=rank == size - 1)


class TestDeepseekPPStageEmbedding(CustomTestCase):
    def test_without_speculative_decoding_only_the_first_stage_embeds(self):
        for rank in range(4):
            with self.subTest(rank=rank):
                self.assertEqual(
                    pp_stage_needs_embedding(_pp_group(rank=rank, size=4), None),
                    rank == 0,
                )

    def test_speculative_decoding_adds_the_last_stage(self):
        wants = [
            pp_stage_needs_embedding(_pp_group(rank=rank, size=4), "EAGLE")
            for rank in range(4)
        ]
        self.assertEqual(wants, [True, False, False, True])

    def test_middle_stages_never_embed(self):
        self.assertFalse(pp_stage_needs_embedding(_pp_group(rank=2, size=4), "EAGLE"))

    def test_without_pipeline_parallelism_the_single_stage_embeds_either_way(self):
        for spec in (None, "EAGLE"):
            with self.subTest(spec=spec):
                self.assertTrue(
                    pp_stage_needs_embedding(_pp_group(rank=0, size=1), spec)
                )


class TestDeepseekDSAPPHandoff(CustomTestCase):
    def test_skip_topk_pp_handoff_uses_exported_hidden_states(self):
        for rows in (2, 0):
            for deferred_finalize in (False, True):
                with self.subTest(rows=rows, deferred_finalize=deferred_finalize):
                    self._run_forward(rows, deferred_finalize)

    def _run_forward(self, rows, deferred_finalize):
        class Group:
            def __init__(self):
                self.all_reduce_calls = 0

            def all_reduce(self, value):
                self.all_reduce_calls += 1
                return value

        forward_batch = SimpleNamespace(
            can_run_tbo=False,
            forward_mode=ForwardMode.DECODE,
            residual_stream=None,
            reuse_dsa_topk_indices=False,
            spec_info=None,
        )
        expected_hidden = torch.ones(rows, 4)
        expected_topk = torch.ones(rows, 3, dtype=torch.int32) if rows else None
        group = Group()
        finalize = Mock(return_value=expected_hidden)

        class Layer:
            def __call__(self, *args, **kwargs):
                stream = deepseek_v2.residual_batch.stream_of(forward_batch)
                if deferred_finalize:
                    hidden = stream.record(DeferredFinalize(), PLAIN_ADD)
                else:
                    hidden = stream.record(
                        expected_hidden,
                        PLAIN_ADD,
                        declared_sum=SumGroup.TP,
                    )
                assert isinstance(hidden, OwedOutput)
                assert group.all_reduce_calls == 0
                return hidden, expected_topk

        model = DeepseekV2Model.__new__(DeepseekV2Model)
        torch.nn.Module.__init__(model)
        model.use_dsa = True
        model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=False)
        model.config = SimpleNamespace(num_hidden_layers=2)
        model.start_layer = 0
        model.end_layer = 1
        model.layers = [Layer()]
        model.embed_tokens = torch.nn.Identity()
        model.layers_to_capture = []
        model.next_full_attention_layer_id = {}
        model.pp_ffn_from = ()
        model.llama_4_scaling_config = None

        finalizer_patch = (
            patch.object(DeferredFinalize, "complete", finalize)
            if deferred_finalize
            else patch.object(DeferredFinalize, "complete")
        )
        with (
            patch.object(model, "_dsa_forward_uses_topk", return_value=True),
            patch.object(deepseek_v2, "dsa_layer_skips_topk", return_value=True),
            patch.object(deepseek_v2, "get_dsa_index_topk", return_value=3),
            patch.object(deepseek_v2, "BumpAllocator", return_value=None),
            patch.object(deepseek_v2, "check_cuda_graph_backend", return_value=True),
            patch.object(residual_stream, "_sum_group", return_value=group),
            finalizer_patch,
        ):
            proxy = model.forward(
                input_ids=torch.zeros(rows, dtype=torch.long),
                positions=torch.zeros(rows, dtype=torch.long),
                forward_batch=forward_batch,
            )

        if deferred_finalize:
            finalize.assert_called_once_with()
            self.assertEqual(group.all_reduce_calls, 0)
        else:
            finalize.assert_not_called()
            self.assertEqual(group.all_reduce_calls, 1)
        self.assertIsNone(forward_batch.residual_stream)
        self.assertEqual(proxy["hidden_states"].shape, (rows, 4))
        torch.testing.assert_close(proxy["hidden_states"], expected_hidden)
        if rows:
            self.assertIs(proxy["topk_indices"], expected_topk)
            torch.testing.assert_close(proxy["topk_indices"], expected_topk)
        else:
            self.assertEqual(proxy["topk_indices"].shape, (0, 3))
            self.assertEqual(proxy["topk_indices"].dtype, torch.int32)
            self.assertEqual(
                proxy["topk_indices"].device, proxy["hidden_states"].device
            )


# A GLM-5.2-shaped DSA-MoE stack: a dense first layer, full index layers that
# compute their own top-k and shared ones that reuse the previous layer's.
_INDEXER_TYPES = [
    "full",
    "full",
    "shared",
    "shared",
    "full",
    "full",
    "shared",
    "shared",
]
_TOPK_LOG = {}


def _config(**overrides):
    fields = dict(
        architectures=["GlmMoeDsaForCausalLM"],
        num_hidden_layers=8,
        hidden_size=16,
        vocab_size=32,
        pad_token_id=None,
        first_k_dense_replace=1,
        moe_layer_freq=1,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        intermediate_size=24,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        num_attention_heads=2,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        q_lora_rank=8,
        kv_lora_rank=8,
        rope_theta=10000.0,
        rope_scaling=None,
        max_position_embeddings=64,
        index_topk=3,
        indexer_types=_INDEXER_TYPES,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class _Norm(nn.Module):
    """Add + RMS norm, the residual pair as the fused kernel returns it."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def _norm(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.variance_epsilon) * self.weight

    def fuse_input_quant(self, layer):
        self.fused_quant = layer

    def forward(self, x, residual=None, post_residual_addition=None):
        if residual is None:
            return self._norm(x)
        x = x + residual
        return self._norm(x), x


class _Attention(nn.Module):
    """Sparse attention over each token's top-k earlier tokens; a full index
    layer picks them, a shared one reuses the previous layer's."""

    def __init__(self, config, hidden_size, layer_id, **kwargs):
        super().__init__()
        self.layer_id, self.k = layer_id, config.index_topk
        self.fused_qkv_a_proj_with_mqa = nn.Linear(hidden_size, hidden_size, False)
        self.q_b_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.skips_topk = dsa_layer_skips_topk(config, layer_id)
        if not self.skips_topk:
            self.indexer = nn.Linear(hidden_size, 1, bias=False)

    def prepare_qkv_latent(self, *args, **kwargs):
        raise AssertionError("not called without the latent adapter")

    def maybe_use_decode_attn_tp(self, forward_batch):
        return nullcontext()

    def forward(self, positions, hidden_states, forward_batch, zero_allocator, **kw):
        values = torch.tanh(
            self.q_b_proj(self.fused_qkv_a_proj_with_mqa(hidden_states))
        )
        topk = kw["prev_topk_indices"]
        if not self.skips_topk:
            n = hidden_states.shape[0]
            score = self.indexer(hidden_states).squeeze(-1).expand(n, n)
            later = torch.arange(n)[None, :] > torch.arange(n)[:, None]
            topk = score.masked_fill(later, -1e9).topk(self.k, dim=-1).indices
            topk = topk.to(torch.int32)
        _TOPK_LOG[self.layer_id] = topk
        return self.o_proj(values[topk.long()].mean(1)), topk


class _Mlp(nn.Module):
    def __init__(self, hidden_size, intermediate_size, **kwargs):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x, *args):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(torch.nn.functional.silu(gate) * up)


class _Experts(nn.Module):
    def __init__(self, experts, hidden_size, intermediate_size):
        super().__init__()
        self.w13_weight = nn.Parameter(
            torch.zeros(experts, 2 * intermediate_size, hidden_size)
        )
        self.w2_weight = nn.Parameter(
            torch.zeros(experts, hidden_size, intermediate_size)
        )
        self.moe_runner_config = SimpleNamespace(inplace=False)


class _Moe(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        h, i = config.hidden_size, config.moe_intermediate_size
        self.top_k = config.num_experts_per_tok
        self.gate = nn.Linear(h, config.n_routed_experts, bias=False)
        self.experts = _Experts(config.n_routed_experts, h, i)
        self.shared_experts = _Mlp(h, i)

    def forward(self, x, forward_batch, gemm_output_zero_allocator=None):
        weights, ids = torch.softmax(self.gate(x), dim=-1).topk(self.top_k, dim=-1)
        out = self.shared_experts(x)
        for j in range(self.top_k):
            gate, up = torch.einsum(
                "nh,nih->ni", x, self.experts.w13_weight[ids[:, j]]
            ).chunk(2, dim=-1)
            act = torch.nn.functional.silu(gate) * up
            out = out + weights[:, j : j + 1] * torch.einsum(
                "ni,nhi->nh", act, self.experts.w2_weight[ids[:, j]]
            )
        return out


def _parallel(rank, size):
    from sglang.test import boundary_fixtures as fixture

    return fixture.parallel_of(
        attn_dp=1,
        attn_tp=1,
        pp_rank=rank,
        pp_size=size,
        pp_group=SimpleNamespace(
            is_first_rank=rank == 0,
            is_last_rank=rank == size - 1,
            rank_in_group=rank,
            world_size=size,
        ),
    )


@contextlib.contextmanager
def _stage(rank, size, handoff="", partition="2,2,2,2", tbo=False):
    """What building and running one pipeline stage of DeepseekV2Model reads:
    the real stack, layer and boundaries, with stub attention, MoE and norm."""
    from sglang.srt.layers.layer_boundary.fusions import cutedsl
    from sglang.test import boundary_fixtures as fixture

    parallel = _parallel(rank, size)
    with contextlib.ExitStack() as stack:
        stack.enter_context(fixture.planning(parallel))
        stack.enter_context(patch.dict(os.environ, SGLANG_PP_LAYER_PARTITION=partition))
        stack.enter_context(envs.SGLANG_PP_FFN_HANDOFF_STAGES.override(handoff))
        for module, name, value in (
            (layer_list, "get_parallel", lambda: parallel),
            (deepseek_v2, "get_parallel", lambda: parallel),
            (
                deepseek_v2,
                "get_exec",
                lambda: SimpleNamespace(
                    overlap=SimpleNamespace(enable_two_batch_overlap=tbo)
                ),
            ),
            (
                deepseek_v2,
                "get_spec",
                lambda: SimpleNamespace(speculative_algorithm=None),
            ),
            (
                deepseek_v2,
                "get_moe_a2a_backend",
                lambda: SimpleNamespace(
                    is_deepep=lambda: False,
                    is_mooncake=lambda: False,
                    is_deepep_v2=lambda: False,
                ),
            ),
            (deepseek_v2, "DeepseekV2AttentionMLA", _Attention),
            (deepseek_v2, "DeepseekV2MoE", _Moe),
            (deepseek_v2, "DeepseekV2MLP", _Mlp),
            (deepseek_v2, "RMSNorm", _Norm),
            (
                deepseek_v2,
                "VocabParallelEmbedding",
                lambda v, h, **kw: nn.Embedding(v, h),
            ),
            (deepseek_v2, "get_embedding_tp_kwargs", lambda: {}),
            (deepseek_v2, "can_defer_cp_decode_attn_tp", lambda: False),
            (deepseek_v2, "maybe_prefetch_next_full_attention_kv", lambda *a: None),
            (deepseek_v2, "check_cuda_graph_backend", lambda *a: False),
            (deepseek_v2, "get_attn_backend", lambda: SimpleNamespace(use_mha=False)),
            (cutedsl, "install_cutedsl_fusion", lambda *a, **kw: None),
        ):
            stack.enter_context(patch.object(module, name, value))
        yield


def _init_weights(model):
    """The same value for the same name on every stage."""
    for name, param in model.named_parameters():
        generator = torch.Generator().manual_seed(zlib.crc32(name.encode()))
        value = torch.randn(param.shape, generator=generator) * 0.3
        param.data.copy_(value + 1 if name.endswith("layernorm.weight") else value)
    return model


def _build(rank, size, handoff="", **kw):
    with _stage(rank, size, handoff, **kw):
        return _init_weights(DeepseekV2Model(_config()))


def _batch():
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        can_run_tbo=False,
        residual_stream=None,
        reuse_dsa_topk_indices=False,
        spec_info=None,
        attn_cp_metadata=None,
    )


def _run(models, handoff=""):
    """Run the stages in order; return the final hidden states, the logits, the
    top-k each layer used and each stage's handoff tensors."""
    _TOPK_LOG.clear()
    input_ids = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8])
    positions = torch.arange(len(input_ids))
    proxy, sent = None, []
    for rank, model in enumerate(models):
        with _stage(rank, len(models), handoff), torch.no_grad():
            out = model(input_ids, positions, _batch(), pp_proxy_tensors=proxy)
        if isinstance(out, PPProxyTensors):
            sent.append({k: (v.shape, v.dtype) for k, v in out.tensors.items()})
            proxy = PPProxyTensors({k: v.clone() for k, v in out.tensors.items()})
    head = torch.Generator().manual_seed(7)
    logits = out @ torch.randn(out.shape[1], 32, generator=head)
    return out, logits, dict(_TOPK_LOG), sent


class TestPPFfnHandoff(CustomTestCase):
    def test_stages_match_without_handoff_and_one_stage(self):
        single = _run([_build(0, 1)])
        off = _run([_build(r, 4) for r in range(4)])
        for handoff in ("2", "0,1,2", "1"):
            with self.subTest(handoff=handoff):
                on = _run([_build(r, 4, handoff) for r in range(4)], handoff)
                for got, want in ((on, off), (on, single)):
                    self.assertTrue(torch.equal(got[0], want[0]))
                    self.assertTrue(torch.equal(got[1], want[1]))
                    self.assertEqual(got[2].keys(), want[2].keys())
                    for layer, topk in want[2].items():
                        self.assertTrue(torch.equal(got[2][layer], topk), layer)
                # The same tensors cross every cut: hidden states, residual, top-k.
                self.assertEqual(on[3], off[3])
        self.assertEqual(
            off[3][2].keys(), {"hidden_states", "residual", "topk_indices"}
        )

    def test_halves_hold_only_their_part(self):
        attn, ffn = _build(2, 4, "2"), _build(3, 4, "2")
        self.assertEqual((attn.start_layer, attn.end_layer), (4, 6))
        self.assertEqual((ffn.start_layer, ffn.end_layer), (6, 8))
        self.assertEqual((attn.pp_ffn_to, attn.pp_ffn_from), ((5,), ()))
        self.assertEqual((ffn.pp_ffn_to, ffn.pp_ffn_from), ((), (5,)))
        self.assertEqual((attn.ffn_layers, ffn.ffn_layers), (range(4, 5), range(5, 8)))
        self.assertEqual(
            {n for n, _ in attn.layers[5].named_parameters()},
            {
                "self_attn.fused_qkv_a_proj_with_mqa.weight",
                "self_attn.q_b_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.indexer.weight",
                "input_layernorm.weight",
            },
        )
        self.assertEqual(
            sorted(n for n, _ in ffn.layers[5].named_parameters()),
            sorted(
                n
                for n, _ in _build(2, 4).layers[5].named_parameters()
                if n.startswith(("mlp.", "post_attention_layernorm."))
            ),
        )
        self.assertIsNone(attn.layers[5].ffn_boundary)
        self.assertIsNone(ffn.layers[5].attn_boundary)

    def test_weight_names_are_held_once(self):
        def names(handoff):
            return [
                {f"model.{n}" for n in _build(r, 4, handoff).state_dict()}
                for r in range(4)
            ]

        off, on = names(""), names("2")
        everything = set().union(*off)
        self.assertEqual(set().union(*on), everything)
        for stages in (off, on):
            for a in range(4):
                for b in range(a + 1, 4):
                    self.assertFalse(stages[a] & stages[b], (a, b))
        self.assertEqual(
            on[3] - off[3],
            {
                n
                for n in off[2]
                if n.startswith(
                    ("model.layers.5.mlp.", "model.layers.5.post_attention_layernorm.")
                )
            },
        )
        # The loader keeps on each stage exactly the layer weights it holds.
        for handoff, stages in (("", off), ("2", on)):
            for rank, held in enumerate(stages):
                model = _build(rank, 4, handoff)
                kept = {
                    n
                    for n in everything
                    if deepseek_weight_loader.get_layer_id(n) is not None
                    and deepseek_weight_loader._holds_layer_part(
                        model, deepseek_weight_loader.get_layer_id(n), n
                    )
                }
                self.assertEqual(kept, {n for n in held if ".layers." in n})

    def test_checkpoint_names_of_the_moved_layer(self):
        attn = SimpleNamespace(start_layer=39, end_layer=59, ffn_layers=range(39, 58))
        ffn = SimpleNamespace(start_layer=59, end_layer=78, ffn_layers=range(58, 78))
        for name, owner in (
            ("model.layers.58.self_attn.q_b_proj.weight", attn),
            ("model.layers.58.self_attn.indexer.wk.weight", attn),
            ("model.layers.58.self_attn.kv_a_layernorm.weight", attn),
            ("model.layers.58.input_layernorm.weight", attn),
            ("model.layers.58.post_attention_layernorm.weight", ffn),
            ("model.layers.58.mlp.gate.weight", ffn),
            ("model.layers.58.mlp.gate.e_score_correction_bias", ffn),
            ("model.layers.58.mlp.experts.17.down_proj.weight_scale", ffn),
            ("model.layers.58.mlp.shared_experts.gate_proj.weight", ffn),
            ("model.layers.59.mlp.experts.0.up_proj.weight", ffn),
            ("model.layers.57.mlp.experts.0.up_proj.weight", attn),
        ):
            with self.subTest(name=name):
                for model in (attn, ffn):
                    self.assertEqual(
                        deepseek_weight_loader._holds_layer_part(
                            model, int(name.split(".")[2]), name
                        ),
                        model is owner,
                    )

    def test_unset_keeps_the_layer_tree(self):
        for rank in range(4):
            model = _build(rank, 4)
            self.assertEqual(model.pp_ffn_from + model.pp_ffn_to, ())
            self.assertEqual(
                model.ffn_layers, range(model.start_layer, model.end_layer)
            )
            self.assertTrue(
                all(
                    type(layer) is deepseek_v2.DeepseekV2DecoderLayer
                    for layer in model.layers[model.start_layer : model.end_layer]
                )
            )

    def test_refusals(self):
        def resolve(handoff, size=4, config=None, **kw):
            with _stage(
                0,
                size,
                handoff,
                partition=",".join(["2"] * size) if size > 1 else "8",
                **kw,
            ):
                return pp_ffn_handoff_layers(config or _config())

        self.assertEqual(resolve(""), ())
        self.assertEqual(resolve("2"), (5,))
        self.assertEqual(resolve("2, 0"), (1, 5))
        for handoff, kw, message in (
            ("3", {}, "no next stage"),
            ("4", {}, "no next stage"),
            ("-1", {}, "no next stage"),
            ("0", {"size": 1}, "needs pipeline parallelism"),
            ("0", {"config": _config(first_k_dense_replace=2)}, "dense FFN"),
            ("2", {"tbo": True}, "two-batch overlap"),
        ):
            with self.subTest(handoff=handoff, kw=kw):
                with self.assertRaisesRegex(ValueError, message):
                    resolve(handoff, **kw)
        for fusion in ("_use_mnnvl_cutedsl_fusion", "_use_megamoe_epilogue_fusion"):
            with (
                self.subTest(fusion=fusion),
                patch.object(deepseek_v2, fusion, lambda: True),
            ):
                with self.assertRaisesRegex(ValueError, "fusions"):
                    resolve("2")

    def test_fp8_dense_install_converts_each_half_where_it_runs(self):
        from sglang.srt.models.deepseek_common import glm_fp8_dense

        def converted(model):
            with (
                patch.dict(
                    sys.modules,
                    {
                        "sglang.kernels.ops.gemm.glm_fp8_dense": SimpleNamespace(
                            GlmFp8Linear=lambda layer: "fp8"
                        )
                    },
                ),
                patch.object(
                    glm_fp8_dense,
                    "quantize_weight",
                    lambda w: (w.to(torch.float8_e4m3fn), torch.zeros(1)),
                ),
            ):
                glm_fp8_dense.install(model, "all", Mock())
            return {
                (i, name.rsplit(".", 1)[0])
                for i in range(8)
                for name, buffer in model.layers[i].named_buffers()
                if name.endswith("glm_fp8_scale")
            }

        attn_modules = (
            "self_attn.q_b_proj",
            "self_attn.o_proj",
            "self_attn.fused_qkv_a_proj_with_mqa",
        )
        shared = ("mlp.shared_experts.gate_up_proj", "mlp.shared_experts.down_proj")
        off = [converted(_build(r, 4)) for r in (2, 3)]
        on = [converted(_build(r, 4, "2")) for r in (2, 3)]
        self.assertEqual(
            off[0], {(i, m) for i in (4, 5) for m in attn_modules + shared}
        )
        self.assertEqual(on[0], off[0] - {(5, m) for m in shared})
        self.assertEqual(on[1], off[1] | {(5, m) for m in shared})
        # The norm that quantizes for a projection sits on the projection's stage.
        attn, ffn = _build(2, 4, "2"), _build(3, 4, "2")
        converted(attn), converted(ffn)
        self.assertIs(
            attn.layers[5].input_layernorm.fused_quant,
            attn.layers[5].self_attn.fused_qkv_a_proj_with_mqa,
        )
        self.assertIs(
            ffn.layers[5].post_attention_layernorm.fused_quant,
            ffn.layers[5].mlp.shared_experts.gate_up_proj,
        )

    def test_start_up_log_line(self):
        from sglang.srt.models import glm4_moe

        with (
            patch.object(glm4_moe, "_GLM_P_FP8_DENSE", ""),
            patch.object(glm4_moe, "precompile_sm107_splitk_tactics", lambda: False),
        ):
            for rank, held in ((2, "attention only"), (3, "ffn only"), (1, None)):
                model = _build(rank, 4, "2")
                model.pp_group = _parallel(rank, 4).pp_group
                with self.assertLogs(glm4_moe.logger, "INFO") as logs:
                    glm4_moe.logger.info("start")
                    glm4_moe.GlmMoeDsaForCausalLM.precompile_kernels_after_loading(
                        SimpleNamespace(model=model)
                    )
                lines = [l for l in logs.output if "PP FFN handoff" in l]
                if held is None:
                    self.assertEqual(lines, [])
                    continue
                layer = model.layers[5]
                size = sum(p.nbytes for p in layer.parameters()) / 1e9
                self.assertEqual(
                    lines,
                    [
                        f"INFO:{glm4_moe.logger.name}:PP FFN handoff: stage {rank} "
                        f"layer 5 {held}, weights {size:.2f} GB"
                    ],
                )

    def test_refuses_other_architectures(self):
        from sglang.srt.model_executor.model_runner import ModelRunner

        def runner(arch, draft=False):
            return SimpleNamespace(
                is_draft_worker=draft,
                model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=[arch])
                ),
            )

        with envs.SGLANG_PP_FFN_HANDOFF_STAGES.override("2"):
            for arch in ("DeepseekV3ForCausalLM", "Glm5NextForConditionalGeneration"):
                with (
                    self.subTest(arch=arch),
                    self.assertRaisesRegex(ValueError, "only"),
                ):
                    ModelRunner.load_model(runner(arch))
            # A GLM target and its draft pass the check and go on to load.
            for model_runner in (
                runner("GlmMoeDsaForCausalLM"),
                runner("GlmMoeDsaForCausalLMNextN", True),
            ):
                with self.assertRaises(AttributeError):
                    ModelRunner.load_model(model_runner)


if __name__ == "__main__":
    unittest.main()
