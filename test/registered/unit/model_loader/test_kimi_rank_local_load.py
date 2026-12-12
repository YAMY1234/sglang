"""CPU checkpoint filtering through the real K3.1 model and native weight loaders."""

import builtins
import json
import os
import re
import struct
import sys
import tempfile
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import safetensors
import safetensors.torch
import torch
from sglang.srt.configs.kimi_k3 import KimiK31Config
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    set_global_expert_location_metadata,
)
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.model_loader import loader as loader_mod
from sglang.srt.model_loader import weight_utils as weight_utils_mod
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.weight_utils import (
    buffered_multi_thread_safetensors_weights_iterator,
    safetensors_weights_iterator,
)
from sglang.srt.models.kimi_k3 import KimiK31ForConditionalGeneration
from sglang.srt.runtime_context import SpawnRanks, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def tiny_config():
    text = KimiLinearConfig(
        architectures=["KimiK3LinearForCausalLM"],
        vocab_size=128,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_experts=16,
        num_experts_per_token=2,
        num_shared_experts=1,
        moe_intermediate_size=128,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        linear_attn_config={
            "full_attn_layers": [2],
            "kda_layers": [1],
            "num_heads": 8,
            "head_dim": 16,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
        },
        first_k_dense_replace=0,
        routed_expert_hidden_size=64,
        latent_moe_use_norm=True,
        mla_use_output_gate=True,
        dsa_config={
            "dsa_layers": [2],
            "index_num_heads": 8,
            "index_head_dim": 32,
            "index_rope_dim": 0,
            "index_topk": 16,
            "index_k_norm_type": "layernorm",
            "indexer_use_fp8": False,
        },
    )
    return KimiK31Config(
        text_config=text,
        vision_config=dict(
            vt_num_hidden_layers=1,
            vt_num_attention_heads=2,
            vt_hidden_size=32,
            vt_intermediate_size=64,
            qkv_hidden_size=32,
            patch_size=2,
            init_pos_emb_height=2,
            init_pos_emb_width=2,
            init_pos_emb_time=1,
        ),
        language_only=False,
        encoder_only=False,
    )


def quant_config():
    return CompressedTensorsConfig.from_config(
        {
            "format": "mxfp4-pack-quantized",
            "quant_method": "compressed-tensors",
            "quantization_status": "compressed",
            "ignore": [
                "re:.*self_attn.*",
                "re:.*shared_experts.*",
                "re:.*mlp\\.(gate|up|gate_up|down)_proj.*",
                "re:.*lm_head.*",
                "re:.*vision_tower.*",
                "re:.*mm_projector.*",
            ],
            "config_groups": {
                "group_0": {
                    "format": "mxfp4-pack-quantized",
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "type": "float",
                        "symmetric": True,
                        "strategy": "group",
                        "group_size": 32,
                        "scale_dtype": "torch.uint8",
                    },
                }
            },
        }
    )


@contextmanager
def rank_scope(rank, tp=8, ep=8, attn_tp=None):
    reset_context()
    publish(
        ServerArgs(
            model_path="dummy",
            device="cpu",
            tp_size=tp,
            ep_size=ep,
            moe_runner_backend="triton",
        ),
        role="test",
        ranks=SpawnRanks(world_rank=rank),
    )
    attn_tp = tp if attn_tp is None else attn_tp
    group = SimpleNamespace(
        rank_in_group=rank % tp, world_size=tp, ca_comm=None, cpu_group=None
    )
    attn_group = SimpleNamespace(
        rank_in_group=rank % attn_tp,
        world_size=attn_tp,
        ca_comm=None,
        cpu_group=None,
    )
    pp_group = SimpleNamespace(
        is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
    )
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with (
            parallel_scope(
                tp_group=group,
                attn_tp_group=attn_group,
                moe_ep_group=group,
                tp_size=tp,
                tp_rank=rank % tp,
                moe_ep_size=ep,
                moe_ep_rank=rank % ep,
                moe_tp_size=tp // ep,
                moe_tp_rank=rank // ep,
                attn_tp_size=attn_tp,
                attn_tp_rank=rank % attn_tp,
                attn_dp_size=tp // attn_tp,
                attn_dp_rank=rank // attn_tp,
                pp_group=pp_group,
            ),
            torch.device("cpu"),
        ):
            yield
    finally:
        torch.set_default_dtype(old_dtype)
        reset_context()


def build_model():
    # CPU-only fixtures replace stream construction and the CUDA GEMM tactic
    # registry import. Native model construction, parameter loaders, fusions,
    # and post-load correctness checks all run unchanged.
    with (
        patch("torch.cuda.Stream", return_value=None),
        patch.dict(
            sys.modules,
            {
                "sglang.kernels.ops.gemm.cutedsl_bf16_gemm": SimpleNamespace(
                    register_tgv_m_ranges=lambda *a: None
                )
            },
        ),
    ):
        return KimiK31ForConditionalGeneration(tiny_config(), quant_config())


def checkpoint():
    """Reverse the runtime fusions into the real checkpoint's per-tensor names."""
    with rank_scope(0, tp=1, ep=1):
        model = build_model()
    weights = {}

    def put(name, value):
        name = name.replace(".mlp.", ".block_sparse_moe.")
        # Exercise both accepted HF layer prefixes.
        name = name.replace(
            "language_model.model.layers.1.", "language_model.layers.1."
        )
        weights[name] = value.contiguous().clone()

    for index, (name, param) in enumerate(model.named_parameters()):
        if ".experts." in name and name.endswith("_bias"):
            # The real checkpoint has no expert biases; these native buffers
            # are initialized to zero by Mxfp4MoEMethod.create_weights.
            continue
        value = ((torch.arange(param.numel()) + index * 7) % 127 + 1).reshape(
            param.shape
        )
        value = value.to(param.dtype)
        if ".experts.w" in name:
            for expert_id, expert in enumerate(value):
                for projection, part in (
                    zip(("w1", "w3"), expert.chunk(2, dim=0))
                    if ".w13_" in name
                    else [("w2", expert)]
                ):
                    suffix = (
                        "weight_scale" if name.endswith("_scale") else "weight_packed"
                    )
                    key = re.sub(
                        r"experts\.w(?:13|2)_.*",
                        f"experts.{expert_id}.{projection}.{suffix}",
                        name,
                    )
                    if suffix == "weight_scale":
                        part = part[:, None, :, None]
                    put(key, part)
        elif ".fused_qkvg_proj." in name:
            for proj, part in zip(("q", "k", "v", "g"), value.chunk(4, dim=0)):
                put(name.replace("fused_qkvg_proj", f"{proj}_proj"), part)
        elif ".gate_up_proj." in name:
            for proj, part in zip(("gate", "up"), value.chunk(2, dim=0)):
                put(name.replace("gate_up_proj", f"{proj}_proj"), part)
        elif ".qkv_conv1d." in name:
            for proj, part in zip(("q", "k", "v"), value.chunk(3, dim=0)):
                put(name.replace("qkv_conv1d", f"{proj}_conv1d"), part)
        elif ".fused_qkv_a_proj_with_mqa." in name:
            put(name.replace("fused_qkv_a_proj_with_mqa", "q_a_proj"), value[:32])
            put(
                name.replace("fused_qkv_a_proj_with_mqa", "kv_a_proj_with_mqa"),
                value[32:],
            )
        else:
            put(name, value)
    put(
        "language_model.model.layers.9.block_sparse_moe.experts.0.w1.weight_packed",
        torch.ones(128, 32, dtype=torch.uint8),
    )
    put("language_model.model.layers.0.self_attn.rotary_emb.inv_freq", torch.ones(16))
    return weights


class CountingOpen:
    """Account tensor payload requested from the real safetensors reader.

    This is logical read volume; OS readahead/page-cache disk traffic differs.
    """

    def __init__(self, original, counts, *args, **kwargs):
        self.reader = original(*args, **kwargs)
        self.counts = counts

    def __enter__(self):
        self.reader.__enter__()
        return self

    def __exit__(self, *args):
        return self.reader.__exit__(*args)

    def keys(self):
        return self.reader.keys()

    def get_tensor(self, name):
        tensor = self.reader.get_tensor(name)
        self.counts[name] = tensor.numel() * tensor.element_size()
        return tensor


class TestKimiRankLocalLoad(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.weights = checkpoint()
        cls.path = os.path.join(cls.tmp.name, "model.safetensors")
        safetensors.torch.save_file(cls.weights, cls.path)
        assert os.path.getsize(cls.path) < 50_000_000

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def load(self, model, enabled, multithread=True, disable_mmap=False):
        loader = DefaultModelLoader(
            LoadConfig(
                load_format="safetensors",
                model_loader_extra_config={
                    "enable_rank_local_load": enabled,
                    "enable_multithread_load": multithread,
                    "num_threads": 2,
                },
            )
        )
        source = DefaultModelLoader.Source(
            self.tmp.name,
            None,
            weight_name_filter_factory=model.get_weight_name_filter,
        )
        resolved = DefaultModelLoader.ResolvedSource(
            source, self.tmp.name, (self.path,), True
        )
        counts = {}
        read_sizes = []
        original = safetensors.safe_open

        class CountingFile:
            def __init__(self, *args, **kwargs):
                self.file = builtins.open(*args, **kwargs)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return self.file.__exit__(*args)

            def __getattr__(self, name):
                return getattr(self.file, name)

            def read(self, *args):
                data = self.file.read(*args)
                read_sizes.append(len(data))
                return data

            def readinto(self, data):
                size = self.file.readinto(data)
                read_sizes.append(size)
                return size

        original_raw = weight_utils_mod._filtered_safetensors_weights_without_mmap

        def counted_raw(*args):
            for name, tensor in original_raw(*args):
                counts[name] = tensor.numel() * tensor.element_size()
                yield name, tensor

        original_load = safetensors.torch.load

        def counted_load(data):
            result = original_load(data)
            counts.update(
                {name: t.numel() * t.element_size() for name, t in result.items()}
            )
            return result

        runtime = SimpleNamespace(
            weight_loader_disable_mmap=disable_mmap,
            weight_loader_prefetch_checkpoints=False,
            weight_loader_prefetch_num_threads=1,
            weight_loader_drop_cache_after_load=False,
        )
        with (
            patch.object(loader_mod, "get_model", return_value=runtime),
            patch(
                "safetensors.safe_open",
                side_effect=lambda *a, **kw: CountingOpen(original, counts, *a, **kw),
            ),
            patch.object(
                weight_utils_mod,
                "_filtered_safetensors_weights_without_mmap",
                side_effect=counted_raw,
            ),
            patch("safetensors.torch.load", side_effect=counted_load),
        ):
            with patch.object(weight_utils_mod, "open", CountingFile, create=True):
                model.load_weights(
                    loader._get_weights_iterator(source, resolved_source=resolved)
                )
        self.last_read_bytes = sum(read_sizes)
        return counts

    def assert_parameters_equal(self, full, local):
        full = dict(full.named_parameters())
        local = dict(local.named_parameters())
        self.assertEqual(full.keys(), local.keys())
        for name, expected in full.items():
            actual = local[name]
            self.assertEqual(expected.dtype, actual.dtype, name)
            self.assertEqual(expected.shape, actual.shape, name)
            self.assertTrue(
                torch.equal(
                    expected.detach().contiguous().view(torch.uint8),
                    actual.detach().contiguous().view(torch.uint8),
                ),
                name,
            )

    def test_bitwise_equivalence_and_payload_two_ranks(self):
        for rank, attn_tp, multithread, disable_mmap in (
            (3, 8, True, True),
            (7, 4, True, True),
            (3, 8, False, False),
            (7, 4, True, False),
        ):
            with self.subTest(rank=rank), rank_scope(rank, attn_tp=attn_tp):
                full, local = build_model(), build_model()
                full_count = self.load(full, False, multithread, disable_mmap)
                full_read_bytes = self.last_read_bytes
                local_count = self.load(local, True, multithread, disable_mmap)
                if disable_mmap:
                    self.assertEqual(full_read_bytes, os.path.getsize(self.path))
                    header_bytes = os.path.getsize(self.path) - sum(full_count.values())
                    self.assertEqual(
                        self.last_read_bytes, header_bytes + sum(local_count.values())
                    )
                    self.assertLess(self.last_read_bytes, full_read_bytes)
                    print(
                        f"raw_read_bytes full={full_read_bytes} filtered={self.last_read_bytes} header={header_bytes}"
                    )
                self.assert_parameters_equal(full, local)
                keep = local.get_weight_name_filter()
                self.assertEqual(set(local_count), {n for n in self.weights if keep(n)})
                self.assertEqual(
                    sum(full_count.values()),
                    sum(t.numel() * t.element_size() for t in self.weights.values()),
                )
                self.assertLess(sum(local_count.values()), sum(full_count.values()))
                experts = {
                    int(re.search(r"\.experts\.(\d+)\.", n)[1])
                    for n in local_count
                    if ".experts." in n
                }
                self.assertEqual(experts, {2 * rank, 2 * rank + 1})
                print(
                    f"rank={rank} TP=8 EP=8 attn_TP={attn_tp} disable_mmap={disable_mmap} threads={multithread} full_payload={sum(full_count.values())} local_payload={sum(local_count.values())} parameters={len(list(local.named_parameters()))} BITWISE_PASS"
                )

    def test_eplb_physical_mapping(self):
        with rank_scope(3):
            # Reordered placement with duplicate physical replicas. Loading
            # uses all local replicas, even if dispatch picks just one.
            physical = torch.tensor(
                [[5, 5, 1, 2, 3, 4, 12, 12, 7, 8, 9, 10, 11, 6, 13, 14]] * 2
            )
            logical = torch.full((2, 16, 16), -1, dtype=torch.int64)
            for layer in range(2):
                for expert in range(16):
                    ids = (physical[layer] == expert).nonzero().flatten()
                    logical[layer, expert, : len(ids)] = ids
            metadata = ExpertLocationMetadata(
                physical, physical, logical, logical, (logical != -1).sum(-1), 8, None
            )
            set_global_expert_location_metadata(metadata)
            full, local = build_model(), build_model()
            self.load(full, False)
            counts = self.load(local, True)
            self.assert_parameters_equal(full, local)
            self.assertEqual(
                {
                    int(re.search(r"\.experts\.(\d+)\.", n)[1])
                    for n in counts
                    if ".experts." in n
                },
                {12},
            )

    def test_language_only_and_pipeline_bounds(self):
        with rank_scope(3):
            model = build_model()
            model.config.language_only = True
            model.language_model.model.start_layer = 1
            keep = model.get_weight_name_filter()
            self.assertFalse(keep("vision_tower.patch_embed.proj.weight"))
            self.assertFalse(
                keep("language_model.model.layers.0.self_attn.q_proj.weight")
            )
            self.assertTrue(keep("language_model.layers.1.self_attn.q_b_proj.weight"))
            self.assertFalse(
                keep("language_model.model.layers.9.self_attn.q_b_proj.weight")
            )

    def test_global_expert_parameter_is_retained(self):
        with rank_scope(3):
            model = build_model()
            model.language_model.model.layers[
                0
            ].mlp.experts.w13_weight._sglang_require_global_experts = True
            keep = model.get_weight_name_filter()
            self.assertTrue(
                keep(
                    "language_model.model.layers.0.block_sparse_moe.experts.0.w1.weight_packed"
                )
            )
            self.assertFalse(
                keep(
                    "language_model.model.layers.0.block_sparse_moe.experts.0.w2.weight_packed"
                )
            )

    def test_raw_reader_ranges_empty_scalars_and_invalid_headers(self):
        path = os.path.join(self.tmp.name, "ranges.safetensors")
        values = {
            "empty": torch.empty(0, 3, dtype=torch.bfloat16),
            "scalar": torch.tensor(-0.0, dtype=torch.float32),
            "packed": torch.arange(64, dtype=torch.uint8).reshape(8, 8),
            "skip": torch.ones(1024, dtype=torch.bfloat16),
        }
        safetensors.torch.save_file(values, path)
        with patch(
            "safetensors.safe_open",
            side_effect=AssertionError("mmap must stay disabled"),
        ):
            actual = dict(
                weight_utils_mod._filtered_safetensors_weights_without_mmap(
                    path, lambda n: n != "skip"
                )
            )
        self.assertEqual(set(actual), {"empty", "scalar", "packed"})
        for name, value in actual.items():
            self.assertTrue(
                torch.equal(
                    value.reshape(-1).view(torch.uint8),
                    values[name].reshape(-1).view(torch.uint8),
                )
            )

        with open(path, "rb") as f:
            blob = f.read()
        header_size = struct.unpack("<Q", blob[:8])[0]
        header = json.loads(blob[8 : 8 + header_size])
        header["skip"]["shape"] = [1023]
        bad_header = json.dumps(header).encode()
        with open(path, "wb") as f:
            f.write(
                struct.pack("<Q", len(bad_header))
                + bad_header
                + blob[8 + header_size :]
            )
        with self.assertRaisesRegex(ValueError, "Invalid safetensors tensor metadata"):
            list(
                weight_utils_mod._filtered_safetensors_weights_without_mmap(
                    path, lambda n: n != "skip"
                )
            )
        with open(path, "wb") as f:
            f.write(blob[:-1])
        with self.assertRaisesRegex(ValueError, "payload size mismatch"):
            list(
                weight_utils_mod._filtered_safetensors_weights_without_mmap(
                    path, lambda n: False
                )
            )

    def test_draft_without_hook_and_mtp_prefix_remap(self):
        runtime = SimpleNamespace(
            weight_loader_disable_mmap=True,
            weight_loader_prefetch_checkpoints=False,
            weight_loader_prefetch_num_threads=1,
            weight_loader_drop_cache_after_load=False,
        )
        config = LoadConfig(
            model_loader_extra_config={
                "enable_rank_local_load": True,
                "enable_multithread_load": False,
            }
        )
        loader = DefaultModelLoader(config)
        source = DefaultModelLoader.Source(
            self.tmp.name, None, model_config=SimpleNamespace(is_draft_model=True)
        )
        resolved = DefaultModelLoader.ResolvedSource(
            source, self.tmp.name, (self.path,), True
        )
        with patch.object(loader_mod, "get_model", return_value=runtime):
            # DFlash2 has no target ownership hook and must retain its native
            # full iterator when it inherits the target's loader extra config.
            self.assertEqual(
                {
                    n
                    for n, _ in loader._get_weights_iterator(
                        source, resolved_source=resolved
                    )
                },
                set(self.weights),
            )

        path = os.path.join(self.tmp.name, "mtp.safetensors")
        safetensors.torch.save_file(
            {
                f"model.mtp.layers.{i}.weight": torch.tensor([i], dtype=torch.int32)
                for i in range(2)
            },
            path,
        )
        source.prefix = "prefix."
        source.weight_name_filter_factory = lambda: (
            lambda n: n == "prefix.model.mtp.layers.0.weight"
        )
        config.draft_model_idx = 1
        resolved = DefaultModelLoader.ResolvedSource(
            source, self.tmp.name, (path,), True
        )
        with patch.object(loader_mod, "get_model", return_value=runtime):
            weights = list(
                loader._get_weights_iterator(source, resolved_source=resolved)
            )
        self.assertEqual([n for n, _ in weights], ["prefix.model.mtp.layers.0.weight"])
        self.assertEqual(weights[0][1].item(), 1)

    def test_incompatible_reader_options_rejected(self):
        for iterator in (
            safetensors_weights_iterator,
            buffered_multi_thread_safetensors_weights_iterator,
        ):
            extra = (
                {"max_workers": 1}
                if iterator is buffered_multi_thread_safetensors_weights_iterator
                else {}
            )
            for options in ({"prefetch": True},):
                with (
                    self.subTest(iterator=iterator.__name__, options=options),
                    self.assertRaisesRegex(ValueError, "no whole-file prefetch"),
                ):
                    list(
                        iterator(
                            [self.path],
                            weight_name_filter=lambda n: True,
                            **extra,
                            **options,
                        )
                    )
        for value in ("true", 1):
            with self.assertRaisesRegex(ValueError, "boolean"):
                DefaultModelLoader(
                    LoadConfig(
                        model_loader_extra_config={"enable_rank_local_load": value}
                    )
                )
        with self.assertRaisesRegex(ValueError, "requires AUTO or SAFETENSORS"):
            DefaultModelLoader(
                LoadConfig(
                    load_format=LoadFormat.FASTSAFETENSORS,
                    model_loader_extra_config={"enable_rank_local_load": True},
                )
            )


if __name__ == "__main__":
    unittest.main()
