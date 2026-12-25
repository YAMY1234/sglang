"""Unit tests for model-runner layer discovery."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from torch import nn

from sglang.srt.configs.pp_partition import LayerHalves, PPStageSpan
from sglang.srt.distributed.utils import (
    get_pp_indices,
    get_pp_layer_partition,
    get_pp_stage_span,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    check_layer_types_hybrid_swa_split,
    compute_attention_and_moe_layers,
    resolve_layer_indices,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestComputeAttentionAndMoeLayers(CustomTestCase):
    def test_pipeline_placeholders_preserve_global_layer_ids(self):
        local_attention = SimpleNamespace()
        layer_model = SimpleNamespace(
            layers=[SimpleNamespace(), SimpleNamespace()]
            + [SimpleNamespace(self_attn=SimpleNamespace(attn=local_attention))]
        )

        attention_layers, _, _, _, mha_companion_layers = (
            compute_attention_and_moe_layers(layer_model)
        )

        self.assertEqual(attention_layers, [None, None, local_attention])
        self.assertEqual(mha_companion_layers, [None, None, None])

    def test_model_lists_its_attention_layers(self):
        attention = SimpleNamespace()
        # The attribute paths would find the decoy; the model's list wins.
        layers = [SimpleNamespace(self_attn=SimpleNamespace(attn=object())), object()]
        layer_model = SimpleNamespace(
            layers=layers, get_attention_layers=lambda: [attention, None]
        )

        attention_layers, *_ = compute_attention_and_moe_layers(layer_model)

        self.assertEqual(attention_layers, [attention, None])

        layer_model.get_attention_layers = lambda: [attention]
        with self.assertRaisesRegex(ValueError, "1 entries for 2 layers"):
            compute_attention_and_moe_layers(layer_model)


NUM_LAYERS = 36
GLOBAL_FULL_IDS = list(range(1, NUM_LAYERS, 2))
GLOBAL_SWA_IDS = list(range(0, NUM_LAYERS, 2))


def _hybrid_swa_model_config(*, architecture="Hybrid"):
    return SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[architecture]),
        num_hidden_layers=NUM_LAYERS,
        num_attention_layers=NUM_LAYERS,
        num_nextn_predict_layers=None,
        is_hybrid_swa=True,
        full_attention_layer_ids=list(GLOBAL_FULL_IDS),
        swa_attention_layer_ids=list(GLOBAL_SWA_IDS),
    )


class TestResolveHybridSWALayerIds(CustomTestCase):
    def test_pipeline_stages_own_each_hybrid_layer_once(self):
        """Every hybrid layer belongs to exactly one pipeline stage."""
        for pp_size in (1, 8):
            with self.subTest(pp_size=pp_size), patch.dict(os.environ):
                os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
                full_ids = []
                swa_ids = []
                for rank in range(pp_size):
                    start, end = get_pp_indices(NUM_LAYERS, rank, pp_size)
                    model = SimpleNamespace(start_layer=start, end_layer=end)
                    layer_info = resolve_layer_indices(
                        model=model,
                        model_config=_hybrid_swa_model_config(),
                        is_draft_worker=False,
                    )
                    self.assertEqual(
                        sorted(
                            layer_info.full_attention_layer_ids
                            + layer_info.swa_attention_layer_ids
                        ),
                        list(range(start, end)),
                    )
                    full_ids.extend(layer_info.full_attention_layer_ids)
                    swa_ids.extend(layer_info.swa_attention_layer_ids)

                self.assertEqual(full_ids, GLOBAL_FULL_IDS)
                self.assertEqual(swa_ids, GLOBAL_SWA_IDS)

    def test_model_config_is_shared_and_never_modified(self):
        """Resolving one runner's view must not change the shared ModelConfig."""
        model_config = _hybrid_swa_model_config()
        for start, end in ((0, 4), (4, 9), (0, 1)):
            resolve_layer_indices(
                model=SimpleNamespace(start_layer=start, end_layer=end),
                model_config=model_config,
                is_draft_worker=False,
            )
            self.assertEqual(model_config.full_attention_layer_ids, GLOBAL_FULL_IDS)
            self.assertEqual(model_config.swa_attention_layer_ids, GLOBAL_SWA_IDS)

    def test_multi_layer_mtp_draft_owns_its_depth(self):
        """Each MTP draft runner owns the depth it serves, not layer 0."""
        model_config = _hybrid_swa_model_config(
            architecture="InklingForConditionalGenerationMTP"
        )
        model_config.swa_attention_layer_ids = [0, 2]
        model_config.full_attention_layer_ids = [1]
        model_config.num_nextn_predict_layers = 3

        for depth, swa, full in ((0, [0], []), (1, [], [1]), (2, [2], [])):
            with self.subTest(depth=depth):
                layer_info = resolve_layer_indices(
                    model=SimpleNamespace(mtp_layer_id_is_depth=True),
                    model_config=model_config,
                    is_draft_worker=True,
                    draft_model_idx=depth,
                )
                self.assertTrue(layer_info.draft_owns_its_depth)
                self.assertEqual(layer_info.swa_attention_layer_ids, swa)
                self.assertEqual(layer_info.full_attention_layer_ids, full)

    def test_single_block_mtp_draft_keeps_layer_range_view(self):
        """A draft whose block is always layer 0 is an ordinary [0, 1) slice."""
        model_config = _hybrid_swa_model_config(architecture="MiMoV2MTP")
        model_config.swa_attention_layer_ids = [0]
        model_config.full_attention_layer_ids = []

        layer_info = resolve_layer_indices(
            model=SimpleNamespace(),
            model_config=model_config,
            is_draft_worker=True,
            draft_model_idx=1,
        )

        self.assertFalse(layer_info.draft_owns_its_depth)
        self.assertEqual(layer_info.swa_attention_layer_ids, [0])
        self.assertEqual(layer_info.full_attention_layer_ids, [])


def _partition(value):
    return patch.dict(os.environ, {"SGLANG_PP_LAYER_PARTITION": value})


class TestHalfLayerPipelinePartition(CustomTestCase):
    def test_half_counts_parse_and_quarters_or_wrong_sums_are_refused(self):
        with _partition("13,13.5,13,13.5,13,13.5,13,13.5"):
            self.assertEqual(
                get_pp_layer_partition(8), (13, 13.5, 13, 13.5, 13, 13.5, 13, 13.5)
            )
            self.assertEqual(get_pp_stage_span(106, 1, 8), PPStageSpan(26, 53))
        for value, error in (
            ("13,13.25,13,13.5,13,13.5,13,13.75", "cuts a layer at 13.25"),
            ("0.5,13,13,13.5,13,13.5,13,26.5", "less than one layer"),
        ):
            with (
                self.subTest(value=value),
                _partition(value),
                self.assertRaisesRegex(ValueError, error),
            ):
                get_pp_layer_partition(8)
        with (
            _partition("13,13.5,13,13.5,13,13.5,13,14"),
            self.assertRaisesRegex(ValueError, "does not match num_hidden_layers"),
        ):
            get_pp_indices(106, 0, 8)

    def test_a_stage_owns_kv_for_its_attention_halves_only(self):
        """A stage that opens on a layer's FFN half writes no KV for that layer:
        counting it sizes the pool and the KV layer ids for a layer it never
        attends, and the stages stop agreeing on which stage owns which KV."""
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["Dense"]),
            num_hidden_layers=8,
            num_attention_layers=8,
            num_nextn_predict_layers=None,
            swa_attention_layer_ids=None,
        )
        owned = []
        with _partition("2.5,3,2.5"):
            for rank in range(3):
                span = get_pp_stage_span(8, rank, 3)
                start, end = get_pp_indices(8, rank, 3)
                self.assertEqual((start, end), (span.start_layer, span.end_layer))
                layer_info = resolve_layer_indices(
                    model=SimpleNamespace(start_layer=start, end_layer=end),
                    model_config=model_config,
                    is_draft_worker=False,
                )
                self.assertEqual(
                    layer_info.num_effective_layers,
                    sum(span.runs_attention(layer) for layer in range(8)),
                )
                owned += range(layer_info.start_layer, layer_info.end_layer)
            # The middle stage runs layer 2's FFN and layer 5's attention.
            self.assertEqual(
                [get_pp_stage_span(8, 1, 3).halves_of(layer) for layer in (2, 5)],
                [LayerHalves.FFN, LayerHalves.ATTENTION],
            )
        self.assertEqual(owned, list(range(8)))


def _attention_layers(windows):
    """A model whose RadixAttention layers have the given {layer_id: window}."""
    model = nn.Module()
    model.layers = nn.ModuleList(
        RadixAttention(
            num_heads=1,
            head_dim=8,
            scaling=1.0,
            num_kv_heads=1,
            layer_id=layer_id,
            sliding_window_size=window,
        )
        for layer_id, window in windows.items()
    )
    return model


class TestCheckLayerTypesHybridSWASplit(CustomTestCase):
    def test_accepts_the_windows_the_model_builds(self):
        model = _attention_layers(
            {i: 4095 if i in GLOBAL_SWA_IDS else -1 for i in range(NUM_LAYERS)}
        )
        check_layer_types_hybrid_swa_split(
            model=model, model_config=_hybrid_swa_model_config()
        )

    def test_rejects_layers_whose_attention_disagrees(self):
        # Layer 0 should slide but attends fully; layer 1 should not slide.
        model = _attention_layers({0: -1, 1: 4095, 2: 4095, 3: -1})
        with self.assertRaisesRegex(
            ValueError, r"layers \[0, 1\] .*--disable-hybrid-swa-memory"
        ):
            check_layer_types_hybrid_swa_split(
                model=model, model_config=_hybrid_swa_model_config()
            )

    def test_checks_the_layers_one_pipeline_stage_builds(self):
        model = _attention_layers({34: 4095, 35: -1})
        check_layer_types_hybrid_swa_split(
            model=model, model_config=_hybrid_swa_model_config()
        )


if __name__ == "__main__":
    unittest.main()
