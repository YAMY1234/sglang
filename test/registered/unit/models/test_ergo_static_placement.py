import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.moe.ergo_mega_moe as ergo_mega_moe
import sglang.srt.models.ergo as ergo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NUM_EXPERTS, NUM_RANKS, HIDDEN, INTER = 16, 4, 6, 5
LOCAL = NUM_EXPERTS // NUM_RANKS


def _permutation(seed):
    return torch.randperm(NUM_EXPERTS, generator=torch.Generator().manual_seed(seed)).tolist()


def _fake_module(rank, p2l, stacks):
    """The ErgoMoEFeedForward fields `_load_experts` and the norm gather read."""
    first = rank * LOCAL
    w13, w2 = stacks
    return SimpleNamespace(
        experts=SimpleNamespace(
            w13_weight=w13,
            w2_weight=w2,
            w13_weight_scale=torch.zeros(LOCAL, 2, 3, dtype=torch.uint8),
            w2_weight_scale=torch.zeros(LOCAL, 2, 3, dtype=torch.uint8),
            quant_method=ergo.Mxfp4MoEMethod.__new__(ergo.Mxfp4MoEMethod),
        ),
        quantize_experts_on_load=False,
        host_expert_weights={},
        local_logical_expert_ids=(
            None if p2l is None else torch.tensor(p2l[first : first + LOCAL])
        ),
        first_local_expert_id=first,
        end_local_expert_id=first + LOCAL,
        expert_output_norm=SimpleNamespace(
            scale=torch.randn(
                NUM_EXPERTS, HIDDEN, generator=torch.Generator().manual_seed(7)
            )
        ),
        local_expert_norm_scale_buf=None,
    )


def _load(module, ckpt):
    """Load every leaf from two checkpoint slabs, then gather the norm scales as
    `post_load_weights` does."""
    loaded = {}
    for leaf, slab in ckpt.items():
        n = 0
        for first, end in ((0, 7), (7, NUM_EXPERTS)):
            n += ergo._load_experts(
                module, leaf_name=leaf, experts=slab[first:end], first_expert_id=first
            )
        loaded[leaf] = n
    if module.local_logical_expert_ids is not None:
        scale = module.expert_output_norm.scale.data
        module.local_expert_norm_scale_buf = scale.index_select(
            0, module.local_logical_expert_ids
        ).contiguous()
    return loaded


class TestErgoStaticPlacement(CustomTestCase):
    def test_model_hook_is_off_without_a_map(self):
        cfg = SimpleNamespace(num_hidden_layers=3, num_experts=NUM_EXPERTS)
        for init, eplb, want_none in (("trivial", False, True), ("m.json", True, True), ("m.json", False, False)):
            ctx = SimpleNamespace(moe=SimpleNamespace(init_expert_location=init, enable_eplb=eplb))
            with patch("sglang.srt.runtime_context.get_exec", return_value=ctx):
                got = ergo.ErgoForCausalLM.get_model_config_for_expert_location(cfg)
            self.assertEqual(got is None, want_none, (init, eplb))
            if got is not None:
                self.assertEqual((got.num_layers, got.num_logical_experts), (3, NUM_EXPERTS))

    def test_slots_hold_the_mapped_experts(self):
        g = torch.Generator().manual_seed(0)
        # BF16 stacks are [experts, in, out] in the checkpoint; packed MXFP4 weights
        # and their scales are stored input-last and copied as is.
        bf16 = {k: torch.randn(NUM_EXPERTS, 5, 3, generator=g).to(torch.bfloat16) for k in ("up_proj", "down_proj")}
        packed = {k: torch.randint(0, 255, (NUM_EXPERTS, 3, 5), generator=g, dtype=torch.uint8) for k in ("up_proj", "down_proj")}
        packed |= {k: torch.randint(0, 255, (NUM_EXPERTS, 2, 3), generator=g, dtype=torch.uint8) for k in ("up_proj_scale", "down_proj_scale")}
        for p2l in (None, list(range(NUM_EXPERTS)), _permutation(1)):
            for ckpt, dtype in ((bf16, torch.bfloat16), (packed, torch.uint8)):
                for rank in range(NUM_RANKS):
                    stacks = (torch.zeros(LOCAL, 3, 5, dtype=dtype), torch.zeros(LOCAL, 3, 5, dtype=dtype))
                    m = _fake_module(rank, p2l, stacks)
                    loaded = _load(m, ckpt)
                    self.assertEqual(set(loaded.values()), {LOCAL})
                    want = range(rank * LOCAL, (rank + 1) * LOCAL) if p2l is None else p2l[rank * LOCAL : (rank + 1) * LOCAL]
                    params = ergo._expert_stack_params(m)
                    for leaf, slab in ckpt.items():
                        for j, e in enumerate(want):
                            ref = slab[e].transpose(0, 1) if dtype == torch.bfloat16 else slab[e]
                            self.assertTrue(torch.equal(params[leaf][j], ref), (p2l, leaf, rank, j, e))
                    norm = ergo.ErgoMoEFeedForward.local_expert_norm_scale(m)
                    self.assertTrue(torch.equal(norm, m.expert_output_norm.scale[list(want)]))

    def test_megamoe_launch_takes_the_slot_norm_scales(self):
        m = _fake_module(1, _permutation(2), (None, None))
        m.local_expert_norm_scale_buf = m.expert_output_norm.scale.index_select(0, m.local_logical_expert_ids)
        m.experts = SimpleNamespace(mega_l1_weights=None, mega_l2_weights=None)
        m.rms_norm_eps = 1e-6
        m.local_expert_norm_scale = lambda: ergo.ErgoMoEFeedForward.local_expert_norm_scale(m)
        seen = {}
        fake_dg = SimpleNamespace(fp8_fp4_mega_moe=lambda *a, **kw: seen.update(kw))
        with patch.dict("sys.modules", {"deep_gemm": fake_dg}), patch.object(
            ergo_mega_moe, "_configure_mega_moe_deep_gemm_num_sms", lambda dg: _Null()
        ):
            ergo_mega_moe._launch(m, None, None)
        self.assertIs(seen["post_expert_norm_weight"], m.local_expert_norm_scale_buf)

    def test_layer_output_is_unchanged_in_exact_arithmetic(self):
        # One MoE layer at float64 the way MegaMoE splits it: each rank runs the
        # experts in its slots, the post-expert norm uses the slot's scale, and the
        # combine sums a token's routes in top-k slot order. A placement only moves
        # experts between ranks, so the output is bit-identical.
        g = torch.Generator().manual_seed(3)
        up = torch.randn(NUM_EXPERTS, HIDDEN, INTER, generator=g, dtype=torch.float64)
        down = torch.randn(NUM_EXPERTS, INTER, HIDDEN, generator=g, dtype=torch.float64)
        x = torch.randn(64, HIDDEN, generator=g, dtype=torch.float64)
        logical_ids = torch.stack([torch.randperm(NUM_EXPERTS, generator=g)[:4] for _ in range(64)])
        weights = torch.rand(64, 4, generator=g, dtype=torch.float64)

        def layer(p2l):
            ranks = []
            for rank in range(NUM_RANKS):
                stacks = (torch.zeros(LOCAL, INTER, HIDDEN, dtype=torch.float64), torch.zeros(LOCAL, HIDDEN, INTER, dtype=torch.float64))
                m = _fake_module(rank, p2l, stacks)
                _load(m, {"up_proj": up, "down_proj": down})
                ranks.append(m)
            l2p = list(range(NUM_EXPERTS)) if p2l is None else [p2l.index(e) for e in range(NUM_EXPERTS)]
            physical = torch.tensor(l2p)[logical_ids]
            out = torch.zeros_like(x)
            for k in range(logical_ids.shape[1]):
                for t in range(x.shape[0]):
                    m = ranks[int(physical[t, k]) // LOCAL]
                    slot = int(physical[t, k]) % LOCAL
                    h = x[t] @ m.experts.w13_weight[slot].T
                    h = torch.relu(h) ** 2
                    y = h @ m.experts.w2_weight[slot].T
                    y = y * torch.rsqrt((y * y).mean() + 1e-6) * ergo.ErgoMoEFeedForward.local_expert_norm_scale(m)[slot]
                    out[t] += weights[t, k] * y
            return out

        base = layer(None)
        for seed in (4, 5):
            self.assertTrue(torch.equal(layer(_permutation(seed)), base), seed)


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    unittest.main()
