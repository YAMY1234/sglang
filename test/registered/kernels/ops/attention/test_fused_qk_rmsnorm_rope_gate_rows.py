"""SGLANG_FUSED_QK_NORM_ROPE_ROWS (row-tiled Gluon prefill kernel) against the stock
Triton kernel and a PyTorch reference, at the Qwen3.5 / Qwen3.8-27B full-attention
shape (24 Q heads, 4 KV heads, head_dim 256, rotary 64, gated)."""

import unittest

import torch

from sglang.kernels.ops.attention import fused_qk_rmsnorm_rope_gate_rows as qk_rows
from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
    fused_qk_gemma_rmsnorm_rope_gate,
)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def gemma_rmsnorm(x, weight, eps):
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x * (1.0 + weight.float())).to(dtype)


def reference(q_gate, k, qw, kw, cos_sin, pos_per_lane, eps, hq, hk, hd, rot):
    """pos_per_lane: [T, rot // 2] position of every rotary lane (mrope or not)."""
    T = q_gate.shape[0]
    qg = q_gate.view(T, hq, 2 * hd)
    q, gate = qg[..., :hd], qg[..., hd:]
    q = gemma_rmsnorm(q, qw, eps)
    kk = gemma_rmsnorm(k.view(T, hk, hd), kw, eps)
    half = rot // 2
    lane = torch.arange(half, device=q.device)
    cos = cos_sin[pos_per_lane, lane].float().unsqueeze(1)
    sin = cos_sin[pos_per_lane, half + lane].float().unsqueeze(1)

    def rope(x):
        x1, x2 = x[..., :half].float(), x[..., half:rot].float()
        return torch.cat(
            [(x1 * cos - x2 * sin).to(x.dtype), (x2 * cos + x1 * sin).to(x.dtype), x[..., rot:]],
            dim=-1,
        )

    return rope(q).reshape(T, -1), rope(kk).reshape(T, -1), gate.contiguous()


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
@unittest.skipUnless(qk_rows._HAS_GLUON, "needs triton.experimental.gluon")
class TestFusedQKRMSNormRoPEGateRows(CustomTestCase):
    HQ, HK, HD, ROT, EPS = 24, 4, 256, 64, 1e-6

    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        torch.manual_seed(0)
        self._enabled = qk_rows.ENABLED
        qk_rows.ENABLED = True
        qk_rows._state.update(checked=0, bypass=False, broken=False)

    def tearDown(self):
        qk_rows.ENABLED = self._enabled

    def _inputs(self, T, max_pos=40000):
        dev, dt = "cuda", torch.bfloat16
        q_gate = torch.randn(T, self.HQ * 2 * self.HD, device=dev, dtype=dt)
        k = torch.randn(T, self.HK * self.HD, device=dev, dtype=dt)
        qw = torch.randn(self.HD, device=dev, dtype=dt) * 0.1
        kw = torch.randn(self.HD, device=dev, dtype=dt) * 0.1
        half = self.ROT // 2
        inv = 1e7 ** (-torch.arange(half, device=dev).float() * 2 / self.ROT)
        ang = torch.arange(max_pos, device=dev).float().unsqueeze(1) * inv
        cos_sin = torch.cat([ang.cos(), ang.sin()], dim=-1).to(dt)
        return q_gate, k, qw, kw, cos_sin

    def _run(self, q_gate, k, qw, kw, cos_sin, positions, axis_map, rows_on):
        qk_rows._state["bypass"] = not rows_on
        try:
            return fused_qk_gemma_rmsnorm_rope_gate(
                q_gate, k, qw, kw, cos_sin, positions, self.EPS,
                self.HQ, self.HK, self.HD, self.ROT,
                has_gate=True, mrope_axis_map=axis_map,
            )
        finally:
            qk_rows._state["bypass"] = False

    def _check(self, T, mrope):
        q_gate, k, qw, kw, cos_sin = self._inputs(T)
        half = self.ROT // 2
        if mrope:
            # Text-only mrope: three equal rows; interleaved axis map [11, 11, 10].
            base = torch.randint(0, 39000, (T,), device="cuda")
            positions = torch.stack([base, base + 1, base + 2]).contiguous()
            axis_map = (torch.arange(half, device="cuda") % 3).to(torch.int32)
            pos_per_lane = positions[axis_map.long(), :].T
        else:
            positions = torch.randint(0, 39000, (T,), device="cuda")
            axis_map = None
            pos_per_lane = positions.unsqueeze(1).expand(T, half)
        self.assertTrue(
            qk_rows.applies(q_gate, k, positions, T, self.HD, self.ROT, True)
        )
        rows = self._run(q_gate, k, qw, kw, cos_sin, positions, axis_map, True)
        stock = self._run(q_gate, k, qw, kw, cos_sin, positions, axis_map, False)
        self.assertFalse(qk_rows._state["broken"], "rows kernel failed to build")
        ref = reference(
            q_gate, k, qw, kw, cos_sin, pos_per_lane, self.EPS,
            self.HQ, self.HK, self.HD, self.ROT,
        )
        for name, a, b, r in zip(("q", "k", "gate"), rows, stock, ref):
            a = a.reshape(T, -1).float()
            b = b.reshape(T, -1).float()
            r = r.reshape(T, -1).float()
            # Same math as stock up to FMA contraction: at most one BF16 ulp apart.
            torch.testing.assert_close(a, b, atol=2e-2, rtol=1.6e-2, msg=name)
            torch.testing.assert_close(a, r, atol=3e-2, rtol=2e-2, msg=name)
        bitwise = all(
            torch.equal(a.view(torch.int16), b.view(torch.int16))
            for a, b in zip(rows, stock)
        )
        print(f"T={T} mrope={mrope} bitwise_vs_stock={bitwise}")

    def test_plain_positions(self):
        for T in (1024, 1031, 8192):
            self._check(T, mrope=False)

    def test_mrope_positions(self):
        for T in (1024, 4099):
            self._check(T, mrope=True)

    def test_small_calls_keep_stock(self):
        q_gate, k, *_ = self._inputs(16)
        positions = torch.zeros(16, dtype=torch.int64, device="cuda")
        self.assertFalse(
            qk_rows.applies(q_gate, k, positions, 16, self.HD, self.ROT, True)
        )


if __name__ == "__main__":
    unittest.main()
