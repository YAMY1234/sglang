"""H100 port check: GDN extend fast paths (origin/qwen38-fn-rubin b72221178d / e1fdb1a776).

Run on a GPU with the fast path on (the switches are read at import time):
    SGLANG_Q38C_EXTEND_FASTPATH=1 SGLANG_GDN_PREFILL_ALPHA_FUSED=1 \
        pytest -q test/manual/h100_port/test_gdn_extend_fastpath.py
Every kernel is compared against a torch reference; the launch-shape changes must be
bit-identical to the stock launch.
"""

import os

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# Qwen3.8-27B GDN dims: 16 q/k heads, 48 v heads, head dim 128.
HQK, HV, D = 16, 48, 128


def _ref_gating(A_log, a, b, dt_bias):
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    beta = torch.sigmoid(b.float()).to(b.dtype).float()
    return g, beta


@pytest.mark.parametrize("T", [1, 7, 511, 512, 4096, 25000])
def test_gating_2d_matches_stock(T):
    from sglang.kernels.ops.attention.linear.fused_gdn_gating import (
        fused_gdn_gating,
        fused_gdn_gating_kernel,
    )

    torch.manual_seed(0)
    dev = "cuda"
    A_log = torch.randn(HV, device=dev, dtype=torch.float32)
    dt_bias = torch.randn(HV, device=dev, dtype=torch.bfloat16)
    # a / b as strided column views of a projection output, as in serving.
    ab = torch.randn(T, 2 * HV + 32, device=dev, dtype=torch.bfloat16)
    a, b = ab[:, :HV], ab[:, HV : 2 * HV]

    g2d, beta2d = fused_gdn_gating(A_log, a, b, dt_bias, launch_cfg=(16, 2))
    # Stock launch (one program per token x 8 heads).
    g_ref = torch.empty_like(g2d)
    beta_ref = torch.empty_like(beta2d)
    fused_gdn_gating_kernel[(T, 1, (HV + 7) // 8)](
        g_ref, beta_ref, A_log, a, b, dt_bias, 1, a.stride(0), b.stride(0),
        HV, 1.0, 20.0, 8, num_warps=1,
    )
    torch.testing.assert_close(g2d, g_ref, rtol=0, atol=0)
    torch.testing.assert_close(beta2d, beta_ref, rtol=0, atol=0)

    g_t, beta_t = _ref_gating(A_log, a, b, dt_bias)
    torch.testing.assert_close(g2d[0], g_t, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(beta2d[0], beta_t, rtol=0, atol=0)

    alpha, beta_e = fused_gdn_gating(A_log, a, b, dt_bias, exp_g=True)
    torch.testing.assert_close(alpha, torch.exp(g_ref), rtol=1e-6, atol=0)
    torch.testing.assert_close(beta_e, beta_ref, rtol=0, atol=0)


@pytest.mark.parametrize("T", [3, 1024, 25000])
def test_l2norm_big_cfg_and_single_launch(T):
    from sglang.kernels.ops.attention.fla.l2norm import (
        L2NORM_BIG_CFG,
        gdn_prefill_qkv_prepare_fwd,
        l2norm_fwd,
    )

    torch.manual_seed(0)
    dev = "cuda"
    x = torch.randn(T * HQK, D, device=dev, dtype=torch.bfloat16)
    y_stock = l2norm_fwd(x, launch_cfg=(16, 8))
    y_big = l2norm_fwd(x, launch_cfg=L2NORM_BIG_CFG)
    torch.testing.assert_close(y_big, y_stock, rtol=0, atol=0)
    ref = F.normalize(x.float(), dim=-1, eps=0).to(x.dtype)
    torch.testing.assert_close(y_stock.float(), ref.float(), rtol=2e-2, atol=2e-2)

    # Adjacent q / k planes (as the fused split allocates them under the fast path).
    qk = torch.randn(2, T, HQK, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(T, HV, D, device=dev, dtype=torch.bfloat16)
    q, k = qk[0], qk[1]
    qn, kn, vn = gdn_prefill_qkv_prepare_fwd(q, k, v)
    torch.testing.assert_close(qn, l2norm_fwd(q.contiguous()), rtol=0, atol=0)
    torch.testing.assert_close(kn, l2norm_fwd(k.contiguous()), rtol=0, atol=0)
    assert vn.data_ptr() == v.data_ptr()


def test_fused_split_adjacent_planes():
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkv_split_gdn_prefill,
    )

    torch.manual_seed(0)
    T = 777
    mixed = torch.randn(T, 2 * HQK * D + HV * D, device="cuda", dtype=torch.bfloat16)
    q, k, v = fused_qkv_split_gdn_prefill(mixed, HQK, HQK, HV, D, D, D)
    q_r, k_r, v_r = torch.split(mixed, [HQK * D, HQK * D, HV * D], dim=-1)
    torch.testing.assert_close(q[0], q_r.view(T, HQK, D), rtol=0, atol=0)
    torch.testing.assert_close(k[0], k_r.view(T, HQK, D), rtol=0, atol=0)
    torch.testing.assert_close(v[0], v_r.view(T, HV, D), rtol=0, atol=0)
    if os.environ.get("SGLANG_Q38C_EXTEND_FASTPATH") == "1":
        assert k.data_ptr() == q.data_ptr() + q.numel() * q.element_size()
