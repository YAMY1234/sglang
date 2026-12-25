"""MXFP8 epilogues stay bitwise identical to FlashInfer's standalone quantizer."""

import os
import subprocess
import sys

import flashinfer
import pytest
import torch

from sglang.kernels.ops.layernorm.rmsnorm_mxfp8 import rmsnorm_mxfp8
from sglang.srt.runtime_context import get_platform
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=100, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or not get_platform().is_blackwell,
    reason="the MXFP8 reference quantizer is Blackwell-only",
)

DEVICE = "cuda"

HIDDEN = 5120
STREAMS = 4


# 9-128 pins the single-tile scale-swizzle bound hc_combine_norm_mxfp8 was
# widened to; 128 is the last row the swizzle addresses without a block offset.
# 8/9 and 48/49 straddle the changes of the row's grid split.
@pytest.mark.parametrize("m", [1, 2, 5, 6, 8, 9, 17, 33, 48, 49, 96, 127, 128])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("backend", ["cuda", "cute-dsl"])
def test_bitwise_identical_to_norm_then_quantize(m: int, scale: float, backend: str):
    from sglang.kernels.ops.layernorm.hc_combine_norm import (
        hc_combine_norm,
        hc_combine_norm_mxfp8,
    )
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    g = torch.Generator(device="cuda").manual_seed(m * 31 + int(scale * 1000))
    x = (
        torch.randn(
            (m, STREAMS * HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g
        )
        * scale
    )
    pre = torch.randn(
        (m, STREAMS), device="cuda", dtype=torch.bfloat16, generator=g
    ).contiguous()
    w = torch.randn((HIDDEN,), device="cuda", dtype=torch.bfloat16, generator=g)
    eps = 1e-6

    y_ref = hc_combine_norm(x, pre, w, eps)
    q_ref, sf_ref = flashinfer_mxfp8_quantize(y_ref, True, 32, backend)
    y, q, sf = hc_combine_norm_mxfp8(x, pre, w, eps)

    assert torch.equal(y, y_ref)
    assert torch.equal(
        q.reshape(-1).view(torch.uint8), q_ref.reshape(-1).view(torch.uint8)
    )
    assert sf.shape == sf_ref.reshape(-1).shape
    assert torch.equal(sf, sf_ref.reshape(-1))


_PADDING_REPLAY = """
import torch
from sglang.kernels.ops.layernorm import hc_combine_norm as mod

alloc = mod._alloc


def poisoned_alloc(m, k, device):
    q, s = alloc(m, k, device)
    return q, s.fill_(0xFF)


mod._alloc = poisoned_alloc
for m in (1, 49, 127):
    g = torch.Generator().manual_seed(m)
    x = torch.randn((m, 4 * 5120), dtype=torch.bfloat16, generator=g)
    pre = torch.randn((m, 4), dtype=torch.bfloat16, generator=g)
    w = torch.randn((5120,), dtype=torch.bfloat16, generator=g)
    for parts in (1, 2, 4):
        mod._parts_for = lambda m, k, p=parts: p
        sf = mod.hc_combine_norm_mxfp8(x, pre, w, 1e-6)[2]
        # A live scale byte is never 0xFF and, for these inputs, never 0.
        assert not (sf == 0xFF).any(), f"m={m} parts={parts}: scale bytes unwritten"
        live = int(sf.count_nonzero())
        assert live == m * 160, f"m={m} parts={parts}: {m * 160 - live} live bytes zeroed"
"""


def test_combine_norm_mxfp8_padding_disjoint_from_live_rows():
    replay = subprocess.run(
        [sys.executable, "-c", _PADDING_REPLAY],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        capture_output=True,
        text=True,
    )
    assert replay.returncode == 0, replay.stderr[-3000:]


def check(x, w, got):
    y, q, sf = got
    expected = flashinfer.norm.rmsnorm(x, w, 1e-6)
    eq, esf = flashinfer.mxfp8_quantize(expected, is_sf_swizzled_layout=True)
    assert torch.equal(y.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(q.view(torch.uint8), eq.view(torch.uint8))
    m = x.shape[0]
    g = torch.arange(40, device=x.device)
    row = torch.arange(m, device=x.device)[:, None]
    offsets = (g // 4) * 512 + ((row % 32) * 4 + row // 32) * 4 + g % 4
    assert torch.equal(sf[offsets], esf.flatten()[offsets])
    pad = torch.ones_like(sf, dtype=torch.bool)
    pad[offsets] = False
    assert torch.count_nonzero(sf[pad]) == 0


@pytest.mark.parametrize("m", [1, 5, 6, 8])
@pytest.mark.parametrize("stride", [1280, 1792])
def test_dynamic_graph(m, stride):
    torch.manual_seed(941)
    x = torch.randn((m, stride), device="cuda", dtype=torch.bfloat16)[:, :1280]
    w = torch.randn(1280, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        check(x, w, rmsnorm_mxfp8(x, w, 1e-6))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = rmsnorm_mxfp8(x, w, 1e-6)
    for scale in [0, 1e-4, 1, 100]:
        x.copy_(torch.randn_like(x) * scale)
        w.copy_(torch.randn_like(w))
        graph.replay()
        check(x, w, got)


def _inputs(m, stride, kind):
    x = torch.randn((m, stride), device="cuda", dtype=torch.float32)
    if kind == "row_scaled":
        x *= torch.exp(3 * torch.randn((m, 1), device="cuda"))
    elif kind == "tiny":
        x *= 1e-30
    elif kind == "huge":
        x *= 3e38
    elif kind == "ties":
        x = torch.round(x * 8) / 8
    elif kind == "signed_zeros":
        x[: m // 2] = 0
        x[m // 2 :, ::3] = -0.0
    return x.to(torch.bfloat16)[:, :1280]


@pytest.mark.parametrize("m", [1024, 4095, 4096, 16385])
@pytest.mark.parametrize("stride", [1280, 1792])
@pytest.mark.parametrize(
    "kind", ["normal", "row_scaled", "tiny", "huge", "ties", "signed_zeros"]
)
def test_k1280_matches_8warp_tl_sum(m, stride, kind, monkeypatch):
    from sglang.kernels.ops.layernorm import rmsnorm_mxfp8 as module

    torch.manual_seed(m)
    x = _inputs(m, stride, kind)
    w = (torch.randn(1280, device="cuda") * 0.1 + 1).to(torch.bfloat16)
    got = rmsnorm_mxfp8(x, w, 1e-6)
    # the kernel as it ran before: tl.sum order, 8 warps
    monkeypatch.setattr(module, "_num_warps", lambda m, block: 8)
    for a, b in zip(got, rmsnorm_mxfp8(x, w, 1e-6)):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


# Ergo prefill under SGLANG_ERGO_P_DENSE_MXFP8_FUSED: each producer against the
# kernels it replaces followed by the quantize models/ergo.py runs today. 8192 rows
# x 8192 is one rank's share of a 32K batch at TP4; 1000 rows pads the scales. About
# one group in 128 has a 1.75 * 2^k amax, where the scale's rounding is decided.
def _ergo_quantize(x):
    return flashinfer.mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32)


def _same_bytes(got, expected):
    assert got.shape == expected.shape and got.dtype == expected.dtype
    assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))


def _ergo_rows(rows, hidden=8192):
    g = torch.Generator(device="cuda").manual_seed(rows)
    branch = torch.randn((rows, hidden), device="cuda", generator=g) * 3
    residual = torch.randn((rows, hidden), device="cuda", generator=g) * 40
    # The zero padding rows of the last rank's sequence shard.
    branch[-5:], residual[-5:] = 0, 0
    weights = [
        torch.randn(hidden, device="cuda", generator=g) * 0.1 + 1 for _ in range(3)
    ]
    sigmoid = torch.sigmoid(torch.randn(hidden, device="cuda", generator=g))
    coefficients = dict(
        branch_coefficient=sigmoid,
        residual_coefficient=torch.sqrt(1 - sigmoid * sigmoid),
    )
    return branch.to(torch.bfloat16), residual, weights, coefficients


@pytest.mark.parametrize("rows", [8192, 1000])
@pytest.mark.parametrize("store_next", [True, False])
def test_ergo_norm_residual_norm_mxfp8(rows, store_next):
    from sglang.kernels.ops.layernorm.ergo_norm_residual import ergo_norm_residual_norm

    branch, residual, (bw, nw, _), coefficients = _ergo_rows(rows)
    kwargs = dict(branch_norm_weight=bw, next_norm_weight=nw, eps=1e-12, **coefficients)
    residual_ref, next_ref = ergo_norm_residual_norm(branch, residual, **kwargs)
    q_ref, scale_ref = _ergo_quantize(next_ref)
    residual_out, next_out, (q, scale) = ergo_norm_residual_norm(
        branch, residual, mxfp8=True, store_next=store_next, **kwargs
    )
    _same_bytes(residual_out, residual_ref)
    if store_next:
        _same_bytes(next_out, next_ref)
    else:
        assert next_out is None
    _same_bytes(q, q_ref)
    _same_bytes(scale, scale_ref)


@pytest.mark.parametrize("rows", [8192, 1000])
@pytest.mark.parametrize("store_next", [True, False])
def test_ergo_moe_out_norm_residual_norm_mxfp8(rows, store_next):
    from sglang.kernels.ops.layernorm.ergo_norm_residual import (
        ergo_moe_out_norm_residual_norm,
        ergo_norm_residual_norm,
    )
    from sglang.kernels.ops.layernorm.fused_rmsnorm import fused_rmsnorm

    shared, residual, (sw, bw, nw), coefficients = _ergo_rows(rows)
    routed = (torch.randn_like(residual) * 0.5).to(torch.bfloat16)
    kwargs = dict(branch_norm_weight=bw, next_norm_weight=nw, eps=1e-12, **coefficients)
    # The sequence-parallel path today: the MoE output norm, then the norm-blend-norm.
    branch = fused_rmsnorm(shared, sw, 1e-12, residual=routed).to(torch.bfloat16)
    residual_ref, next_ref = ergo_norm_residual_norm(branch, residual, **kwargs)
    residual_out, next_out, (q, scale) = ergo_moe_out_norm_residual_norm(
        shared,
        routed,
        residual,
        shared_norm_weight=sw,
        mxfp8=True,
        store_next=store_next,
        **kwargs,
    )
    # Its 4-warp reduction trees differ from fused_rmsnorm's: a BF16 rounding of the
    # MoE output can flip by one ulp, which moves the residual by up to ~bc * ulp.
    torch.testing.assert_close(residual_out, residual_ref, rtol=2**-8, atol=2**-5)
    _, own_next, (own_q, own_scale) = ergo_moe_out_norm_residual_norm(
        shared, routed, residual, shared_norm_weight=sw, mxfp8=True, **kwargs
    )
    torch.testing.assert_close(
        own_next.float(), next_ref.float(), rtol=2**-6, atol=2**-6
    )
    if store_next:
        _same_bytes(next_out, own_next)
    own_q_ref, own_scale_ref = _ergo_quantize(own_next)
    _same_bytes(q, own_q_ref)
    _same_bytes(scale, own_scale_ref)
    _same_bytes(own_q, own_q_ref)
    _same_bytes(own_scale, own_scale_ref)


@pytest.mark.parametrize("rows", [8192, 1000])
def test_relu2_mxfp8(rows):
    from sglang.kernels.ops.activation.activation import relu2
    from sglang.kernels.ops.activation.relu2_mxfp8 import relu2_mxfp8

    g = torch.Generator(device="cuda").manual_seed(rows + 1)
    x = torch.randn((rows, 8192), device="cuda", generator=g) * 4
    # Subnormal squares, all-negative groups (zero scale byte) and zero rows.
    x[: rows // 2, 5::32] = 3e-20
    x[rows // 2 :, :64] = -1
    x[-5:] = 0
    x = x.to(torch.bfloat16)
    q_ref, scale_ref = _ergo_quantize(relu2(x, fast_math=False))
    q, scale = relu2_mxfp8(x)
    _same_bytes(q, q_ref)
    _same_bytes(scale, scale_ref)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
