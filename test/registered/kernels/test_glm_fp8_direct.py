"""SGLANG_GLM_P_FP8_DIRECT: the kernel in front of each FP8 projection writes the MXFP8 operand itself.

Byte equality with today's pair (producer writes BF16, glm_fp8_quant converts it): codes of every row and the packed
scales of every real row, at the served shapes, for
  A  the value GEMM (glm_v_fp8_gemm) against torch.bmm + quantize, every tactic; one compile serves every T;
  B  the 2048-wide q_a_layernorm (norm_quant) against rmsnorm + quantize, BF16 output included;
  C  SiLU-and-multiply (silu_mul_quant) against silu_and_mul + quantize, 2048 and 12288 wide;
  D  quantize with 4 / 8 / 16 rows per block against one row per block.
"""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=420, stage="base-b-kernel-unit", runner_config="1-gpu-small")

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
    pytest.skip("the GLM FP8 prefill kernels need an sm_10x GPU", allow_module_level=True)

from sglang.kernels.ops.activation.activation import silu_and_mul  # noqa: E402
from sglang.kernels.ops.gemm import glm_fp8_dense as D  # noqa: E402
from sglang.kernels.ops.gemm import glm_v_fp8_gemm as V  # noqa: E402
from sglang.kernels.ops.layernorm.norm import rmsnorm  # noqa: E402

DEVICE = torch.device("cuda")
ARCH = V.arch_key(*torch.cuda.get_device_capability())
ROWS = [1, 127, 128, 129, 257, 1024, 5003, 16384]
_RUNNERS = {}


def runner(tactic):
    if tactic.name not in _RUNNERS:
        _RUNNERS[tactic.name] = V.GlmVFp8GemmRunner(tactic, ARCH)
    return _RUNNERS[tactic.name]


def assert_operand_equal(got, ref, rows):
    g, r = got[0].view(torch.uint8), ref[0].view(torch.uint8)
    diff = (g != r).nonzero()
    assert diff.numel() == 0, f"{diff.shape[0]} differing code bytes, first at {diff[:4].tolist()}"
    width = ref[0].shape[1]
    gs = got[1].view(-1, width // 128, 32, 4).permute(0, 3, 2, 1).reshape(-1, width // 128)[:rows]
    rs = ref[1].view(-1, width // 128, 32, 4).permute(0, 3, 2, 1).reshape(-1, width // 128)[:rows]
    diff = (gs != rs).nonzero()
    assert diff.numel() == 0, f"{diff.shape[0]} differing scales (row, group), first at {diff[:4].tolist()}"


def special_rows(x, seed):
    """Zero rows, saturating rows (near the BF16 maximum), BF16 subnormals, one outlier per 128 columns."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    rows, width = x.shape
    kind = torch.arange(rows, device=DEVICE) % 8
    x[kind == 1] *= 1e-2
    cols = (torch.arange(rows, device=DEVICE)[:, None] + torch.arange(0, width, 128, device=DEVICE)[None]) % width
    x[kind == 1] = x[kind == 1].scatter(1, cols[kind == 1], 3.0e4)
    x[kind == 2] *= 2.0**-130
    x[kind == 3] = torch.sign(x[kind == 3]) * 3.0e38
    x[kind == 4] *= 1e-30
    x[5::89] = 0.0
    x[::97] *= 1 + torch.rand((), generator=g, device=DEVICE)
    return x


# ---- A: value GEMM ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tactic", V.TACTICS[ARCH], ids=lambda t: t.name)
@pytest.mark.parametrize("rows", ROWS)
def test_value_bytes_equal_today(tactic, rows):
    a, w = V.dummy_inputs(rows, DEVICE, seed=rows)
    assert V.accepts_attn_output(a) and V.accepts_w_vc(w)
    assert_operand_equal(V.new_pair(runner(tactic), a, w), V.today_pair(a, w), rows)


def test_value_rows_past_t_untouched():
    rows = 129
    a, w = V.dummy_inputs(rows, DEVICE, seed=11)
    codes = torch.full((rows + 64, V.WIDTH), 0x5A, dtype=torch.uint8, device=DEVICE)
    scales = torch.full(((rows + 127) // 128 * V.WIDTH,), 0x5A5A5A5A, dtype=torch.int32, device=DEVICE)
    runner(V.TACTICS[ARCH][0])(a, w, codes[:rows].view(torch.float8_e4m3fn), scales)
    assert (codes[rows:] == 0x5A).all()
    padded = scales.view(-1, V.GROUPS, 32, 4).permute(0, 3, 2, 1).reshape(-1, V.GROUPS)[rows:]
    assert (padded == 0x5A5A5A5A).all()


def test_value_variable_rows_one_compile(monkeypatch):
    r = runner(V.TACTICS[ARCH][0])

    def no_compile(*args, **kwargs):
        raise AssertionError("recompiled for a new row count")

    monkeypatch.setattr(V.cute, "compile", no_compile)
    for rows in (4096, 1, 3001, 16384, 1024, 127):
        a, w = V.dummy_inputs(rows, DEVICE, seed=7 * rows)
        assert_operand_equal(V.new_pair(r, a, w), V.today_pair(a, w), rows)


def test_value_run_feeds_o_proj():
    """run() hands o_proj (GlmFp8Linear) the operand; its output equals o_proj on today's BF16 input."""
    from types import SimpleNamespace

    from sglang.srt.models.deepseek_common.glm_fp8_dense import quantize_weight

    rows = 2048
    a, w = V.dummy_inputs(rows, DEVICE, seed=5)
    weight, scale = quantize_weight(torch.randn((6144, V.WIDTH), device=DEVICE).mul_(0.02).to(torch.bfloat16))
    layer = SimpleNamespace(weight=weight, glm_fp8_scale=scale)
    linear = D.GlmFp8Linear(layer)
    V.RUNNER = runner(V.TACTICS[ARCH][0])
    try:
        carrier = V.run(a, w)
    finally:
        V.RUNNER = None
    assert carrier.dtype == torch.float8_e4m3fn and carrier.shape == (rows, V.WIDTH)
    got = linear.apply(layer, carrier)
    assert not hasattr(carrier, "_glm_fp8_operand"), "the operand must be consumed once"
    out = a.new_empty((rows, V.WIDTH))
    torch.bmm(a.transpose(0, 1), w, out=out.view(-1, V.M_HEADS, V.N_DIM).transpose(0, 1))
    ref = linear.apply(layer, out)
    # Rows whose operand saturated to inf give NaN outputs: compare bytes, and check that most rows are finite.
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    assert ref.isfinite().all(dim=1).float().mean() > 0.5


# ---- B: q_a_layernorm 2048 -------------------------------------------------------------------------------------


@pytest.mark.parametrize("rows", ROWS)
def test_q_a_norm_bytes_equal_today(rows):
    g = torch.Generator(device=DEVICE).manual_seed(rows)
    # the served input: the q columns of fused_qkv_a's [T, 2624] output
    latent = torch.randn((rows, 2624), generator=g, device=DEVICE)
    latent[:, :2048] = special_rows(latent[:, :2048], rows)
    latent = latent.to(torch.bfloat16)
    x = latent[:, :2048]
    weight = (torch.rand(2048, generator=g, device=DEVICE) + 0.5).to(torch.bfloat16)
    ref = torch.empty_like(x)
    rmsnorm(x, weight, ref, 1e-6)
    out = D.norm_quant(x, weight, 1e-6, None)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), "the indexer reads this BF16 output"
    assert_operand_equal(out._glm_fp8_operand, D.quantize(ref), rows)


# ---- C: SiLU-and-multiply --------------------------------------------------------------------------------------


@pytest.mark.parametrize("width", [2048, 12288])
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("per_block", [1, 4, 8, 16])
def test_silu_bytes_equal_today(width, rows, per_block):
    g = torch.Generator(device=DEVICE).manual_seed(rows + width)
    gate_up = special_rows(torch.randn((rows, 2 * width), generator=g, device=DEVICE), rows)
    gate_up = gate_up.clamp(-3.0e38, 3.0e38).to(torch.bfloat16)
    ref = D.quantize(silu_and_mul(gate_up))
    carrier = D.silu_mul_quant(gate_up, per_block)
    assert_operand_equal(carrier._glm_fp8_operand, ref, rows)


# ---- D: rows per block of the separate conversion --------------------------------------------------------------


@pytest.mark.parametrize("width", [2048, 6144, 16384])
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("per_block", [4, 8, 16])
def test_quant_rows_per_block(width, rows, per_block):
    g = torch.Generator(device=DEVICE).manual_seed(rows)
    x = special_rows(torch.randn((rows, width), generator=g, device=DEVICE), rows).to(torch.bfloat16)
    assert_operand_equal(D.quantize(x, per_block), D.quantize(x, 1), rows)


# ---- switch off ------------------------------------------------------------------------------------------------


def test_switch_off_is_today():
    from sglang.srt.environ import envs
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla

    if envs.SGLANG_GLM_P_FP8_DIRECT.get():
        pytest.skip("SGLANG_GLM_P_FP8_DIRECT is set in this environment")
    assert not hasattr(forward_mla, "glm_v_fp8_gemm")
    assert forward_mla.DeepseekMLAForwardMixin.glm_v_fp8 is False
    assert D.QUANT_ROWS == 1, "the separate conversion keeps today's one row per block until the rig says otherwise"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-x"]))
