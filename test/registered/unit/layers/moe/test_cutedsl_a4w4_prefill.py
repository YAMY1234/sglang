"""SGLANG_K31_PREFILL_MOE_A4W4 routed experts.

The direct path hands FlashInfer views of one persistent workspace sized per call (moe_sort outputs, the NVFP4 FC1
output and its MMA-layout scales); with the same tactic it must equal FlashInfer's functional API bit for bit.
"""

import os
import unittest
from unittest import mock

import torch

from sglang.srt.layers.moe.moe_runner import cutedsl_a4w4_prefill as a4w4
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-large")

_E, _H, _I = 8, 512, 256


def _mxfp4_experts(seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w13 = torch.randint(
        0, 256, (_E, 2 * _I, _H // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    w2 = torch.randint(
        0, 256, (_E, _H, _I // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    s13 = torch.randint(
        118,
        122,
        (_E, 2 * _I, _H // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    s2 = torch.randint(
        118, 122, (_E, _H, _I // 32), dtype=torch.uint8, device="cuda", generator=gen
    )
    return w13, s13, w2, s2


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
    "needs an SM10x GPU (FlashInfer CuTe DSL MoE)",
)
class TestCuteDslA4W4DirectPath(CustomTestCase):
    def test_direct_path_matches_functional_api_bitwise(self):
        from flashinfer import cute_dsl_fused_moe
        from flashinfer.fused_moe.cute_dsl.tuner import _get_default_tactic
        from flashinfer.fused_moe.utils import get_hybrid_num_tokens_buckets
        from flashinfer.tllm_enums import ActivationType

        weights = a4w4.prepare_weights(*_mxfp4_experts(0), beta=4.0, lbeta=25.0)
        tactic = _get_default_tactic()
        max_tokens = 1024
        saved = a4w4._table, a4w4._workspace
        a4w4._table = a4w4._TacticTable(
            max_tokens=max_tokens,
            tactics={b: tactic for b in get_hybrid_num_tokens_buckets(max_tokens)},
        )
        a4w4._workspace = None
        self.addCleanup(lambda: setattr(a4w4, "_table", saved[0]))
        self.addCleanup(lambda: setattr(a4w4, "_workspace", saved[1]))
        gen = torch.Generator(device="cuda").manual_seed(1)
        # top_k 1: every output row takes one atomic add, so the finalize is deterministic.
        # Sizes cross the workspace's tile padding (128 rows) and reuse it at a smaller size afterwards.
        for num_tokens in (5, 300, 1024, 37):
            x = torch.randn(num_tokens, _H, device="cuda", generator=gen).bfloat16()
            ids = torch.randint(
                0, _E, (num_tokens, 1), device="cuda", generator=gen, dtype=torch.int32
            )
            w = torch.rand(num_tokens, 1, device="cuda", generator=gen) + 0.5
            direct = torch.empty(num_tokens, _H, dtype=torch.bfloat16, device="cuda")
            a4w4.run(weights, x, ids, w, output=direct)
            x_fp4, x_sf = a4w4._quantize_tokens(weights, x)
            functional = cute_dsl_fused_moe(
                x_fp4,
                x_sf,
                ids,
                w,
                weights.w13,
                weights.w13_sf,
                weights.w1_alpha,
                weights.unit_scale,
                weights.w2,
                weights.w2_sf,
                weights.w2_alpha,
                num_experts=_E,
                top_k=1,
                activation_type=ActivationType.Swiglu.value,
                situ_beta=weights.beta,
                situ_linear_beta=weights.lbeta,
                quant_mode="w4a4",
                tactic=tactic,
            )
            self.assertTrue(torch.equal(direct, functional), num_tokens)
            self.assertGreater(direct.float().abs().sum().item(), 0)


class TestK31F3hoWord(CustomTestCase):
    def test_parse(self):
        for word, want in (("", None), ("0", None), ("1", 12288), ("9000", 9000)):
            with mock.patch.dict(os.environ, {"K31PF_F3HO": word}):
                self.assertEqual(a4w4._f3ho_parse(), want, word)
        with mock.patch.dict(os.environ, {"K31PF_F3HO": "-3"}):
            with self.assertRaises(ValueError):
                a4w4._f3ho_parse()


# The served Rubin tactic at full prefill chunks: tile 128, MMA 128x256, cluster (1, 1), FC1 and FC2.
_RUBIN_GEMM = ((128, 256, 256), (128, 256, 128), (1, 1), False)
_RUBIN_SERVED = (128, _RUBIN_GEMM, _RUBIN_GEMM)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7),
    "needs an SM107 GPU (K31PF_F3HO)",
)
class TestK31F3ho(CustomTestCase):
    """K31PF_F3HO: FC1 equals the served path bit for bit; the output differs only in the order of FC2's atomic adds."""

    def _engage(self, *, top_k, max_rows):
        from flashinfer.fused_moe.utils import get_hybrid_num_tokens_buckets

        from sglang.srt.layers.moe.k31_vendor import f3ho

        weights = a4w4.prepare_weights(*_mxfp4_experts(0), beta=4.0, lbeta=25.0)
        saved = a4w4._table, a4w4._workspace, a4w4._f3ho
        self.addCleanup(
            lambda: [
                setattr(a4w4, k, v)
                for k, v in zip(("_table", "_workspace", "_f3ho"), saved)
            ]
        )
        a4w4._table = a4w4._TacticTable(
            max_tokens=max_rows,
            tactics={b: _RUBIN_SERVED for b in get_hybrid_num_tokens_buckets(max_rows)},
        )
        a4w4._workspace = None
        a4w4._f3ho = None
        ws = a4w4._get_workspace(weights, top_k)
        runner = f3ho.build(
            num_experts=_E,
            hidden=_H,
            inter=_I,
            top_k=top_k,
            min_rows=64,
            max_rows=max_rows,
            fc1_sf_cols=a4w4._fc1_sf_cols(_I),
            device=weights.w13.device,
            served_fc1=ws.fc1,
            served_fc1_sf=ws.fc1_sf,
        )
        return weights, runner

    def _both(self, weights, runner, x, ids, w):
        served = torch.empty(x.shape, dtype=torch.bfloat16, device="cuda")
        a4w4._f3ho = None
        a4w4.run(weights, x, ids, w, output=served)
        hybrid = torch.full_like(served, float("nan"))
        a4w4._f3ho = runner
        a4w4.run(weights, x, ids, w, output=hybrid)
        a4w4._f3ho = None
        return served, hybrid

    def test_matches_served_bitwise_top1(self):
        weights, runner = self._engage(top_k=1, max_rows=2304)
        gen = torch.Generator(device="cuda").manual_seed(2)
        perm = torch.Generator().manual_seed(3)
        # Rows per expert around the 128-row tile and the 256-row pair: a pair takes two tiles, an odd last tile goes to
        # the 1-CTA group. 385 = two pairs; 300 / 384 / 640 = pair(s) + partial / full / full 1-CTA tile; the last set
        # has no 1-CTA tile at all.
        fixed = [
            torch.repeat_interleave(torch.arange(_E), torch.tensor(c))
            for c in (
                [0, 1, 127, 128, 129, 255, 256, 385],
                [257, 300, 384, 512, 0, 640, 1, 129],
                [256, 512, 0, 0, 256, 0, 0, 0],
            )
        ]
        for ids in (
            *(f[torch.randperm(f.numel(), generator=perm)] for f in fixed),
            torch.randint(0, _E, (2048,), generator=torch.Generator().manual_seed(4)),
            torch.randint(0, _E, (700,), generator=torch.Generator().manual_seed(5)),
        ):
            ids = ids.to("cuda", torch.int32).view(-1, 1)
            n = ids.shape[0]
            self.assertTrue(runner.accepts(weights, n, 1), n)
            x = torch.randn(n, _H, device="cuda", generator=gen).bfloat16()
            w = torch.rand(n, 1, device="cuda", generator=gen) + 0.5
            served, hybrid = self._both(weights, runner, x, ids, w)
            self.assertTrue(torch.equal(served, hybrid), n)
            self.assertGreater(served.float().abs().sum().item(), 0)
        self.assertFalse(runner.accepts(weights, 63, 1))
        self.assertFalse(runner.accepts(weights, 2305, 1))

    def test_alternating_split_matches_served_bitwise_top1(self):
        """K31PF_F3HO_BSMS with two splits: both alternating calls on one layer run, and each equals served bit for bit."""
        with mock.patch.dict(os.environ, {"K31PF_F3HO_BSMS": "150,164"}):
            weights, runner = self._engage(top_k=1, max_rows=2304)
        gen = torch.Generator(device="cuda").manual_seed(7)
        ids = torch.randint(0, _E, (2048,), generator=torch.Generator().manual_seed(8))
        ids = ids.to("cuda", torch.int32).view(-1, 1)
        x = torch.randn(2048, _H, device="cuda", generator=gen).bfloat16()
        w = torch.rand(2048, 1, device="cuda", generator=gen) + 0.5
        for _ in range(2):
            served, hybrid = self._both(weights, runner, x, ids, w)
            self.assertTrue(torch.equal(served, hybrid))
        self.assertEqual(runner.alt_calls[id(weights)], 2)

    def test_matches_served_up_to_add_order_top8(self):
        weights, runner = self._engage(top_k=8, max_rows=4096)
        gen = torch.Generator(device="cuda").manual_seed(6)
        for n in (4096, 1500):
            x = torch.randn(n, _H, device="cuda", generator=gen).bfloat16()
            ids = (
                torch.rand(n, _E, device="cuda", generator=gen)
                .topk(8, dim=1)
                .indices.to(torch.int32)
            )
            w = torch.rand(n, 8, device="cuda", generator=gen) + 0.1
            w = (w / w.sum(dim=1, keepdim=True)).contiguous()
            served, hybrid = self._both(weights, runner, x, ids, w)
            rel = (hybrid.float() - served.float()).norm(dim=1) / served.float().norm(
                dim=1
            )
            # BF16 atomic adds of 8 routes in another order: a few BF16 ulps per element.
            self.assertLess(rel.max().item(), 1e-2, n)

    def test_selfcheck_under_bf16_default_dtype(self):
        """Model load runs under a bf16 default dtype; the engage self-check must still pass float32 router weights."""
        weights, runner = self._engage(top_k=8, max_rows=4096)
        saved = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, saved)
        torch.set_default_dtype(torch.bfloat16)
        self.assertLess(
            a4w4._f3ho_selfcheck(runner, weights, 8), a4w4._F3HO_MAX_REL_ERR
        )

    def test_engages_at_first_eligible_call_not_at_tuning(self):
        """The KV pool is sized after load, so tuning at load must leave F3ho unengaged (engaging there shrank the prefill
        pool by 23 %); the first call of >= K31PF_F3HO rows engages it and runs it."""
        from flashinfer.fused_moe.utils import get_hybrid_num_tokens_buckets

        weights = a4w4.prepare_weights(*_mxfp4_experts(0), beta=4.0, lbeta=25.0)
        table = a4w4._TacticTable(
            max_tokens=2048,
            tactics={b: _RUBIN_SERVED for b in get_hybrid_num_tokens_buckets(2048)},
        )
        gen = torch.Generator(device="cuda").manual_seed(9)
        with (
            mock.patch.object(a4w4, "_F3HO", 1024),
            mock.patch.object(a4w4, "_F3HO_STATE", {"declined": None, "calls": 0}),
            mock.patch.object(a4w4, "_f3ho", None),
            mock.patch.object(a4w4, "_f3ho_pending", 0),
            mock.patch.object(a4w4, "_table", None),
            mock.patch.object(a4w4, "_workspace", None),
            mock.patch.object(a4w4, "_tuned_max_tokens", 0),
            mock.patch.object(a4w4, "_run_tuned"),
            mock.patch.object(a4w4, "_resolve_tactics", return_value=table),
        ):
            a4w4.ensure_tuned(weights, top_k=1, max_tokens=2048)
            self.assertIsNone(a4w4._f3ho)
            for n, engaged in ((512, False), (1500, True)):
                x = torch.randn(n, _H, device="cuda", generator=gen).bfloat16()
                ids = torch.randint(
                    0, _E, (n, 1), device="cuda", generator=gen, dtype=torch.int32
                )
                w = torch.rand(n, 1, device="cuda", generator=gen) + 0.5
                out = torch.empty(n, _H, dtype=torch.bfloat16, device="cuda")
                a4w4.run(weights, x, ids, w, output=out)
                self.assertEqual(a4w4._f3ho is not None, engaged, n)
            self.assertEqual(a4w4._F3HO_STATE["calls"], 1)

    def test_declines_on_another_flashinfer_build(self):
        """The vendored kernels are copies of FlashInfer 0.7.2 files: another build must leave the served path alone."""
        import flashinfer

        weights = a4w4.prepare_weights(*_mxfp4_experts(0), beta=4.0, lbeta=25.0)
        with (
            mock.patch.object(a4w4, "_F3HO", 64),
            mock.patch.object(a4w4, "_F3HO_STATE", {"declined": None, "calls": 0}),
            mock.patch.object(a4w4, "_f3ho", None),
            mock.patch.object(flashinfer, "__version__", "0.7.3"),
        ):
            with self.assertLogs(a4w4.logger, "WARNING") as logs:
                a4w4._f3ho_engage(weights, 1, 2048)
            self.assertIsNone(a4w4._f3ho)
        self.assertIn("K31PF_F3HO", logs.output[0])
        self.assertIn("declined", logs.output[0])


if __name__ == "__main__":
    unittest.main()
