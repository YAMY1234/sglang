"""MSPARK_TOWERS_WHERE_USED: Muse Spark builds and loads its vision and audio
towers only on servers that encode media."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.models import muse_spark_omni
from sglang.srt.models.muse_spark import MuseSparkTextForCausalLM
from sglang.srt.models.muse_spark_omni import (
    MuseSparkForConditionalGeneration,
    builds_towers,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

HIDDEN = 8
TOWER_WEIGHTS = (
    "model.vision_tower.blocks.0.attn.q_proj.weight",
    "model.vision_adapter.fc.weight",
    "model.vision_projection.weight",
    "model.audio_tower.conv.weight",
)
TEXT_WEIGHTS = ("model.language_model.embed_tokens.weight", "lm_head.weight")


def _text_init(self, config, quant_config=None, prefix=""):
    nn.Module.__init__(self)
    self.config = config
    self.model = nn.Module()
    self.model.language_model = nn.Module()
    self.model.language_model.embed_tokens = nn.Embedding(4, HIDDEN)
    self.model.language_model.embed_norm = None


def _config():
    return SimpleNamespace(
        text_config=SimpleNamespace(hidden_size=HIDDEN),
        vision_config=SimpleNamespace(),
        audio_config=SimpleNamespace(out_hidden_size=HIDDEN),
        out_hidden_size=HIDDEN,
        projector_hidden_act="gelu",
        projector_hidden_size=HIDDEN,
    )


class TestMuseSparkTowersWhereUsed(CustomTestCase):
    def _patch(self, *, switch, mode, first_pp_rank=True, language_only=False):
        disagg = SimpleNamespace(
            encoder_only=False, language_only=language_only, disaggregation_mode=mode
        )
        parallel = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=first_pp_rank), tp_size=1
        )
        navit = mock.MagicMock()
        navit.return_value.output_size = HIDDEN
        patches = [
            mock.patch.object(muse_spark_omni, "_TOWERS_WHERE_USED", switch),
            mock.patch.object(muse_spark_omni, "get_disagg", return_value=disagg),
            mock.patch.object(muse_spark_omni, "get_parallel", return_value=parallel),
            mock.patch.object(
                muse_spark_omni,
                "get_mm",
                return_value=SimpleNamespace(mm_enable_dp_encoder=True),
            ),
            mock.patch.object(MuseSparkTextForCausalLM, "__init__", _text_init),
            mock.patch.object(muse_spark_omni, "NaViT", navit),
            mock.patch.object(muse_spark_omni, "NaViTAdapter", mock.MagicMock()),
            mock.patch.object(muse_spark_omni, "ReplicatedLinear", mock.MagicMock()),
            mock.patch.object(muse_spark_omni, "AudioEncoder", mock.MagicMock()),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def _has_towers(self, model):
        return [
            hasattr(model.model, name)
            for name in (
                "vision_tower",
                "vision_adapter",
                "vision_projection",
                "audio_tower",
            )
        ]

    def test_truth_table(self):
        """Only a P/D decode server and prefill stages after the first drop the
        towers, and only with the switch on."""
        cases = [
            # switch, mode, first PP rank, builds
            (False, "decode", True, True),
            (False, "prefill", False, True),
            (True, "null", True, True),
            (True, "null", False, True),
            (True, "prefill", True, True),
            (True, "prefill", False, False),
            (True, "decode", True, False),
        ]
        for switch, mode, first, expected in cases:
            with self.subTest(switch=switch, mode=mode, first=first):
                self._patch(switch=switch, mode=mode, first_pp_rank=first)
                self.assertEqual(builds_towers(), expected)
                model = MuseSparkForConditionalGeneration(_config())
                self.assertEqual(self._has_towers(model), [expected] * 4)
                self.doCleanups()

    def test_decode_skips_tower_weights(self):
        """A server without towers reads no tower tensor from the checkpoint and
        passes the text tensors on unchanged."""
        self._patch(switch=True, mode="decode")
        model = MuseSparkForConditionalGeneration(_config())
        loaded = []
        with mock.patch.object(
            MuseSparkTextForCausalLM,
            "load_weights",
            lambda self, weights: loaded.extend(name for name, _ in weights),
        ):
            model.load_weights(
                (name, torch.zeros(1)) for name in TOWER_WEIGHTS + TEXT_WEIGHTS
            )
        self.assertEqual(loaded, list(TEXT_WEIGHTS))

    def test_switch_off_still_reads_tower_weights(self):
        """With the switch off a decode server keeps loading every tower tensor."""
        self._patch(switch=False, mode="decode")
        model = MuseSparkForConditionalGeneration(_config())
        self.assertFalse(model.skip_towers)
        with mock.patch.object(
            MuseSparkTextForCausalLM,
            "load_weights",
            lambda self, weights: list(weights),
        ):
            with self.assertRaises(KeyError):
                model.load_weights(
                    iter([("model.vision_adapter.fc.weight", torch.zeros(1))])
                )


if __name__ == "__main__":
    unittest.main()
