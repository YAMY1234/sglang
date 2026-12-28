"""Start-up line of the DEP decode all-to-all switches (MSPARK_A2A_DIRECT / PUSH /
SCALEBITS): the values the built MoE layers run with, or a warning naming a switch
that is set while no decode a2a is built."""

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

from sglang.srt.configs.muse_spark import MuseSparkTextConfig
from sglang.srt.layers.muse_spark import muse_spark_layers
from sglang.srt.layers.rotary_embedding import base as rotary_embedding_base
from sglang.srt.models import muse_spark
from sglang.srt.runtime_context import get_parallel

register_cpu_ci(est_time=10, stage="base-a", runner_config="cpu")

SWITCHES = ("MSPARK_A2A_DIRECT", "MSPARK_A2A_PUSH", "MSPARK_A2A_SCALEBITS")


def _moe_layer(per_token_fp4: bool):
    """The state set_dp_dispatcher reads: an FP4 layer with per-token activation
    scales, or a BF16 layer."""
    return SimpleNamespace(
        nvfp4_checkpoint=per_token_fp4,
        experts=SimpleNamespace(
            use_marlin=False,
            quant_config=SimpleNamespace(use_per_token_activation=per_token_fp4),
        ),
    )


def _bind(layers, *, ptfp4, direct, push, scalebits):
    env = {"SGLANG_MUSE_DEP_A2A_PTFP4": "1" if ptfp4 else "0"}
    with ExitStack() as stack:
        stack.enter_context(mock.patch.dict(os.environ, env))
        for name, value in (
            ("_A2A_DIRECT", direct or push),
            ("_A2A_PUSH", push),
            ("_A2A_SCALEBITS", scalebits),
            ("_ptfp4_global_inv", lambda device, value: "inv"),
        ):
            stack.enter_context(mock.patch.object(muse_spark, name, value))
        stack.enter_context(mock.patch.object(torch.cuda, "current_device", lambda: 0))
        for layer in layers:
            muse_spark.MuseSpark1xMoE.set_dp_dispatcher(layer, object(), True)


class TestMuseSparkDepA2aLog(CustomTestCase):
    def _lines(self, moe_layers, env=None):
        clean = {name: "0" for name in SWITCHES}
        clean.update(env or {})
        with (
            mock.patch.dict(os.environ, clean),
            self.assertLogs(muse_spark.logger, "INFO") as logs,
        ):
            muse_spark.logger.info("start")
            muse_spark._log_dep_a2a(moe_layers)
        return [(r.levelname, r.getMessage()) for r in logs.records[1:]]

    def test_line_has_built_values(self):
        for direct, push, scalebits in (
            (False, False, False),
            (True, False, False),
            (False, True, True),
            (True, False, True),
        ):
            with self.subTest(direct=direct, push=push, scalebits=scalebits):
                fp4, bf16 = _moe_layer(True), _moe_layer(False)
                _bind(
                    [bf16, fp4, bf16],
                    ptfp4=True,
                    direct=direct,
                    push=push,
                    scalebits=scalebits,
                )
                built = (int(direct or push), int(push), int(scalebits))
                self.assertEqual(
                    self._lines([bf16, fp4, bf16]),
                    [
                        (
                            "INFO",
                            "muse_spark: decode a2a direct=%d push=%d scalebits=%d"
                            % built,
                        )
                    ],
                )
                # BF16 layers send BF16 rows and take none of the switches.
                self.assertFalse(
                    bf16._dp_a2a_direct or bf16._dp_a2a_push or bf16._dp_a2a_scalebits
                )
                self.assertEqual(fp4._dp_ptfp4_inv, "inv" if built[0] else None)

    def test_switch_without_ptfp4_path_is_zero(self):
        layers = [_moe_layer(True), _moe_layer(False)]
        _bind(layers, ptfp4=False, direct=True, push=True, scalebits=True)
        self.assertEqual(
            self._lines(layers, {name: "1" for name in SWITCHES}),
            [("INFO", "muse_spark: decode a2a direct=0 push=0 scalebits=0")],
        )

    def test_warning_when_nothing_built(self):
        self.assertEqual(self._lines(None), [])
        self.assertEqual(
            self._lines(None, {"MSPARK_A2A_PUSH": "1", "MSPARK_A2A_SCALEBITS": "1"}),
            [
                (
                    "WARNING",
                    "muse_spark: MSPARK_A2A_PUSH, MSPARK_A2A_SCALEBITS set but no "
                    "DEP decode a2a is built; ignored",
                )
            ],
        )

    def test_cpu_model_without_dep_warns(self):
        """A model built without the DEP decode a2a (no CUDA here) logs only the
        warning, never the decode a2a line."""
        config = MuseSparkTextConfig(
            hidden_size=64,
            head_dim=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=96,
            moe_hidden_size=32,
            moe_intermediate_size=32,
            num_local_experts=4,
            num_experts_per_tok=2,
            num_hidden_layers=2,
            vocab_size=128,
            sliding_window=5,
            layer_types=["sliding_attention", "full_attention"],
            mlp_layer_types=["dense", "sparse"],
            bos_token_id=0,
            eos_token_id=1,
            pad_token_id=2,
        )
        group = SimpleNamespace(name="tp", world_size=1, rank_in_group=0)
        pp_group = SimpleNamespace(
            rank_in_group=0, world_size=1, is_first_rank=True, is_last_rank=True
        )
        env = {name: "0" for name in SWITCHES}
        env["MSPARK_A2A_DIRECT"] = "1"
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        self.addCleanup(torch.set_default_dtype, prev)
        with ExitStack() as stack:
            stack.enter_context(published_topology(disable_overlap_schedule=True))
            for target, attr, value in (
                (muse_spark, "_is_cpu", True),
                (rotary_embedding_base, "_is_cpu", True),
                (muse_spark_layers, "_is_cpu", False),
                (muse_spark, "maybe_prepare_dynamic_guests", lambda experts: None),
            ):
                stack.enter_context(mock.patch.object(target, attr, value))
            stack.enter_context(
                get_parallel().override(
                    tp_group=group, attn_tp_group=group, pp_group=pp_group, pp_size=1
                )
            )
            stack.enter_context(mock.patch.dict(os.environ, env))
            logs = stack.enter_context(self.assertLogs(muse_spark.logger, "INFO"))
            muse_spark.MuseSpark1xModel(config, None, "model.language_model")
        lines = [
            (r.levelname, r.getMessage())
            for r in logs.records
            if "decode a2a" in r.getMessage()
        ]
        self.assertEqual(
            lines,
            [
                (
                    "WARNING",
                    "muse_spark: MSPARK_A2A_DIRECT set but no DEP decode a2a is "
                    "built; ignored",
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()
