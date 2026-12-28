"""MSPARK_PP_FFN_NEXT: a PP stage's last layer runs only its attention half and the
next stage runs its FFN half first, with outputs and loaded weights unchanged."""

import os
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.configs.muse_spark import MuseSparkTextConfig
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.muse_spark import muse_spark_layers
from sglang.srt.layers.rotary_embedding import base as rotary_embedding_base
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import muse_spark
from sglang.srt.runtime_context import get_exec, get_parallel

register_cpu_ci(est_time=20, stage="base-a", runner_config="cpu")

PP = 4
TOKENS = 11
# Even layers slide (window 4), odd layers attend fully; layer 0 is dense.
LAYER_TYPES = ["sliding_attention", "full_attention"] * 4
# Stage 1 ends on layer 4 (sliding window) or on layer 3 (full attention).
PARTITIONS = {"sliding": "2,3,2,1", "full": "2,2,3,1"}


def _config():
    return MuseSparkTextConfig(
        hidden_size=64,
        head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=96,
        moe_hidden_size=32,
        moe_intermediate_size=32,
        num_local_experts=4,
        num_experts_per_tok=2,
        num_hidden_layers=len(LAYER_TYPES),
        vocab_size=128,
        sliding_window=5,
        layer_types=LAYER_TYPES,
        mlp_layer_types=["dense"] + ["sparse"] * (len(LAYER_TYPES) - 1),
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
    )


def _split(stream):
    """The fp32 stream's bits as two bf16 tensors: a lossless stand-in for the wire."""
    bits = stream.contiguous().view(torch.int32)
    return (bits >> 16).to(torch.int16).view(torch.bfloat16), (bits & 0xFFFF).to(
        torch.int16
    ).view(torch.bfloat16)


def _join(head, tail):
    bits = (head.view(torch.int16).to(torch.int32) << 16) | (
        tail.view(torch.int16).to(torch.int32) & 0xFFFF
    )
    return bits.view(torch.float32)


def _pp_exit_split(branch, stream, post_weight, alpha, beta, eps):
    """pp_exit_split with the in-stage boundary's torch arithmetic and _split."""
    normed = F.rms_norm(post_weight * branch, (branch.shape[-1],), None, eps)
    new_stream = (alpha * stream + beta * normed.to(stream.dtype)).to(stream.dtype)
    return _split(new_stream)


def _pp_entry_norm(head, tail, weight, eps):
    stream = head.float() if tail is None else _join(head, tail)
    normed = F.rms_norm(stream, (stream.shape[-1],), weight, eps)
    return stream, normed.to(head.dtype)


class _Attention(nn.Module):
    """Causal (sliding-window) attention over one sequence in place of the KV-cache
    backend; records the layers it ran."""

    def __init__(self, attn, ran):
        super().__init__()
        self.attn, self.ran = attn, ran

    def forward(self, q, k, v, forward_batch, save_kv_cache=True):
        a = self.attn
        t = q.shape[0]
        q = q.reshape(t, a.tp_q_head_num, a.head_dim).transpose(0, 1).float()
        k = k.reshape(t, a.tp_k_head_num, a.head_dim).transpose(0, 1).float()
        v = v.reshape(t, a.tp_v_head_num, a.head_dim).transpose(0, 1).float()
        group = a.tp_q_head_num // a.tp_k_head_num
        k, v = k.repeat_interleave(group, 0), v.repeat_interleave(group, 0)
        i = torch.arange(t)
        mask = i[:, None] >= i[None, :]
        if a.sliding_window_size > -1:
            mask &= i[:, None] - i[None, :] <= a.sliding_window_size
        scores = (q @ k.transpose(1, 2)) * a.scaling
        out = scores.masked_fill(~mask, float("-inf")).softmax(-1) @ v
        self.ran.append(a.layer_id)
        return out.transpose(0, 1).reshape(t, -1).to(torch.bfloat16)


class _Parallel:
    """The published topology as one PP rank sees it."""

    def __init__(self, rank, world):
        self._real = get_parallel()
        self.pp_size = world
        self.pp_group = SimpleNamespace(
            rank_in_group=rank,
            world_size=world,
            is_first_rank=rank == 0,
            is_last_rank=rank == world - 1,
        )

    def __getattr__(self, name):
        return getattr(self._real, name)


def _checkpoint(model, seed=0):
    """Random tensors under the checkpoint's names for every text weight."""
    gen = torch.Generator().manual_seed(seed)
    attn = model.model.language_model.layers[0].self_attn
    hidden = model.config.hidden_size
    out = []
    params = dict(model.named_parameters())
    params.update(model.named_buffers())
    for name, param in sorted(params.items()):

        def rand(shape, dtype=param.dtype, scale=None):
            scale = shape[-1] ** -0.5 if scale is None else scale
            return (torch.randn(shape, generator=gen) * scale).to(dtype)

        if name.endswith("self_attn.qkv_proj.weight"):
            base = name[: -len("qkv_proj.weight")]
            for proj, rows in (
                ("q_proj", attn.q_size),
                ("k_proj", attn.kv_size),
                ("v_proj", attn.kv_size),
                ("gate_proj", attn.q_size),
            ):
                out.append((f"{base}{proj}.weight", rand((rows, hidden))))
        elif name.endswith("mlp.gate_up_proj.weight"):
            base = name[: -len("gate_up_proj.weight")]
            half = param.shape[0] // 2
            for proj in ("gate_proj", "up_proj"):
                out.append((f"{base}{proj}.weight", rand((half, hidden))))
        elif name.endswith(("layernorm.weight", "norm.weight", "residual_gate.gate")):
            out.append((name, rand(param.shape, scale=0.3)))
        elif name.endswith("e_score_correction_bias"):
            out.append((name, rand(param.shape, scale=0.1)))
        else:
            out.append((name, rand(param.shape)))
    return out


class TestMuseSparkPPFfnNext(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.topology = published_topology(disable_overlap_schedule=True)
        cls.topology.__enter__()
        cls.addClassCleanup(cls.topology.__exit__, None, None, None)

    def setUp(self):
        self.ran = []
        stack = ExitStack()
        self.addCleanup(stack.close)
        for target, attr, value in (
            # The CPU build's model paths (no CUDA stream, CPU expert projections)
            # with the torch norms, so the result does not depend on CPU kernels.
            (muse_spark, "_is_cpu", True),
            (rotary_embedding_base, "_is_cpu", True),
            (muse_spark_layers, "_is_cpu", False),
            (muse_spark, "pp_exit_split", _pp_exit_split),
            (muse_spark, "pp_entry_norm", _pp_entry_norm),
            (muse_spark.MuseSpark1xAttention, "_fused_kv_store", lambda *a: None),
            # Reads the TP group before finding no FP4 experts here.
            (muse_spark, "maybe_prepare_dynamic_guests", lambda experts: None),
        ):
            stack.enter_context(mock.patch.object(target, attr, value))
        group = SimpleNamespace(name="tp", world_size=1, rank_in_group=0)
        stack.enter_context(
            get_parallel().override(tp_group=group, attn_tp_group=group)
        )
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        self.addCleanup(torch.set_default_dtype, prev)

    def _build(self, rank, world, partition, ffn_next, quant_config=None):
        env = {} if partition is None else {"SGLANG_PP_LAYER_PARTITION": partition}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(muse_spark, "_PP_FFN_NEXT", frozenset(ffn_next)),
            mock.patch.object(
                muse_spark, "get_parallel", return_value=_Parallel(rank, world)
            ),
        ):
            model = muse_spark.MuseSparkTextForCausalLM(_config(), quant_config)
            for layer in model.model.language_model.layers:
                attention = getattr(layer, "self_attn", None)
                if attention is not None:
                    attention.attn = _Attention(attention.attn, self.ran)
        return model

    def _load(self, model, checkpoint, rank, world, ffn_next):
        with torch.no_grad():
            for _, param in model.named_parameters():
                param.fill_(float("nan"))
        with (
            mock.patch.object(muse_spark, "_PP_FFN_NEXT", frozenset(ffn_next)),
            mock.patch.object(
                muse_spark, "get_parallel", return_value=_Parallel(rank, world)
            ),
        ):
            model.load_weights(iter(checkpoint))

    def _pipeline(self, partition, ffn_next, checkpoint):
        stages = []
        for rank in range(PP):
            model = self._build(rank, PP, partition, ffn_next)
            self._load(model, checkpoint, rank, PP, ffn_next)
            stages.append(model)
        return stages

    def _forward(self, stages, input_ids):
        fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        positions = torch.arange(len(input_ids))
        proxy, ran = None, []
        for rank, model in enumerate(stages):
            self.ran.clear()
            with mock.patch.object(
                muse_spark, "get_parallel", return_value=_Parallel(rank, len(stages))
            ):
                out = model.model.language_model(
                    input_ids, positions, fb, pp_proxy_tensors=proxy
                )
            ran.append(list(self.ran))
            if rank < len(stages) - 1:
                self.assertIsInstance(out, PPProxyTensors)
                self.assertEqual(
                    {k: (v.shape, v.dtype) for k, v in out.tensors.items()},
                    {
                        k: ((len(input_ids), 64), torch.bfloat16)
                        for k in ("hidden_states", "residual")
                    },
                )
                proxy = PPProxyTensors(dict(out.tensors))
        return out, ran

    def test_pipeline_matches_single_stage_bit_for_bit(self):
        single = self._build(0, 1, None, ())
        checkpoint = _checkpoint(single)
        self._load(single, checkpoint, 0, 1, ())
        input_ids = torch.randint(
            3, 128, (TOKENS,), generator=torch.Generator().manual_seed(1)
        )
        reference, _ = self._forward([single], input_ids)
        self.assertTrue(torch.isfinite(reference.float()).all())
        layer_params = {n for n, _ in single.named_parameters() if ".layers." in n}
        single_params = dict(single.named_parameters())
        for kind, partition in PARTITIONS.items():
            bounds = [0]
            for n in partition.split(","):
                bounds.append(bounds[-1] + int(n))
            for ffn_next in ((), (1,), (0, 1, 2)):
                with self.subTest(last_layer=kind, ffn_next=ffn_next):
                    stages = self._pipeline(partition, ffn_next, checkpoint)
                    out, ran = self._forward(stages, input_ids)
                    self.assertTrue(torch.equal(out, reference))
                    # Attention (and the KV it writes) stays on the stage that owns
                    # the layer in the partition.
                    for rank, layers in enumerate(ran):
                        self.assertEqual(
                            layers, list(range(bounds[rank], bounds[rank + 1]))
                        )
                    # Every layer weight is loaded on exactly one stage, with the
                    # single-stage value.
                    seen = []
                    for model in stages:
                        for name, param in model.named_parameters():
                            if ".layers." in name:
                                seen.append(name)
                                self.assertTrue(
                                    torch.equal(param, single_params[name]), name
                                )
                    self.assertEqual(len(seen), len(set(seen)))
                    self.assertEqual(set(seen), layer_params)
                    for stage in ffn_next:
                        layer = bounds[stage + 1] - 1
                        sent = stages[stage].model.language_model.layers[layer]
                        got = stages[stage + 1].model.language_model.layers[layer]
                        self.assertIsInstance(sent, muse_spark.MuseSpark1xAttentionHalf)
                        self.assertIsInstance(got, muse_spark.MuseSpark1xFfnHalf)
                        self.assertFalse(hasattr(sent, "mlp"))
                        self.assertFalse(hasattr(got, "self_attn"))

    def test_other_half_names_are_skipped_and_unknown_names_raise(self):
        partition, layer = PARTITIONS["sliding"], 4
        prefix = f"model.language_model.layers.{layer}."
        lender = self._build(1, PP, partition, (1,))
        borrower = self._build(2, PP, partition, (1,))
        hidden = torch.zeros(64)
        for model, rank, skipped, unknown in (
            (lender, 1, "mlp.gate.weight", "self_attn.bogus.weight"),
            (lender, 1, "post_feedforward_residual_gate.gate", "bogus.weight"),
            (borrower, 2, "input_layernorm.weight", "mlp.bogus.weight"),
            (borrower, 2, "self_attn.o_proj.weight", "pre_feedforward_layernorm.bogus"),
        ):
            with self.subTest(rank=rank, skipped=skipped, unknown=unknown):
                self._load(model, [(prefix + skipped, hidden)], rank, PP, (1,))
                with self.assertRaisesRegex(ValueError, "outside"):
                    self._load(model, [(prefix + unknown, hidden)], rank, PP, (1,))

    def test_startup_line_on_both_stages(self):
        partition = PARTITIONS["sliding"]
        for rank in range(PP):
            with self.subTest(rank=rank):
                with self.assertLogs(muse_spark.logger, "INFO") as logs:
                    muse_spark.logger.info("start")
                    self._build(rank, PP, partition, (1,))
                lines = [r.getMessage() for r in logs.records]
                expected = (
                    [f"muse_spark: FFN half of layer 4 runs on stage 2 (stage {rank})"]
                    if rank in (1, 2)
                    else []
                )
                self.assertEqual([l for l in lines if "FFN half" in l], expected)

    def test_refusals(self):
        partition = PARTITIONS["sliding"]
        for ffn_next in ((3,), (4,), (-1,)):
            with (
                self.subTest(ffn_next=ffn_next),
                self.assertRaisesRegex(ValueError, "MSPARK_PP_FFN_NEXT"),
            ):
                self._build(0, PP, partition, ffn_next)
        with (
            self.subTest("empty stage"),
            self.assertRaisesRegex(ValueError, "MSPARK_PP_FFN_NEXT"),
        ):
            self._build(0, PP, "2,0,5,1", (1,))
        for target in (
            (muse_spark, "_hopper_kernels_enabled"),
            (layernorm_sp, "layernorm_sp_enabled"),
        ):
            with (
                self.subTest(target[1]),
                mock.patch.object(*target, return_value=True),
                self.assertRaisesRegex(ValueError, "MSPARK_PP_FFN_NEXT"),
            ):
                self._build(1, PP, partition, (1,))
        with (
            self.subTest("routed experts"),
            get_exec().features.override(enable_return_routed_experts=True),
            self.assertRaisesRegex(ValueError, "MSPARK_PP_FFN_NEXT"),
        ):
            self._build(1, PP, partition, (1,))
        # NVFP4 checkpoint whose layer 4 keeps BF16 experts.
        fp4 = SimpleNamespace(
            get_name=lambda: "modelopt_fp4",
            exclude_modules=["model.language_model.layers.4.mlp.experts"],
        )
        for rank in range(PP):
            with (
                self.subTest("bf16 layer", rank=rank),
                self.assertRaisesRegex(ValueError, "MSPARK_PP_FFN_NEXT"),
            ):
                with (
                    mock.patch.dict(
                        os.environ, {"SGLANG_PP_LAYER_PARTITION": partition}
                    ),
                    mock.patch.object(muse_spark, "_PP_FFN_NEXT", frozenset((1,))),
                    mock.patch.object(
                        muse_spark, "get_parallel", return_value=_Parallel(rank, PP)
                    ),
                ):
                    muse_spark.MuseSpark1xModel(_config(), fp4, "model.language_model")
        # A DFLASH tap on the split layer would be taken before its FFN half.
        model = self._build(1, PP, partition, (1,))
        with (
            mock.patch.object(muse_spark, "_PP_FFN_NEXT", frozenset((1,))),
            self.assertRaisesRegex(ValueError, "MSPARK_PP_FFN_NEXT"),
        ):
            model.set_dflash_layers_to_capture([1, 4])


if __name__ == "__main__":
    unittest.main()
