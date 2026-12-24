import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix import (
    _FUSED_MIX_MAX_ROWS,
    fused_hc_mix,
    fused_hc_mix_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HC_COUNT = 4
HIDDEN_SIZE = 2560
LOWRANK = 320


def _reference_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    compute_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Mirrors GatedResidual._mix_compute in hyperconnection.py."""
    x = hyper_input_normed.to(compute_dtype)
    t = F.silu(F.linear(x, w_down.to(compute_dtype)) / hc)
    u = torch.sigmoid(F.linear(t, w_up.to(compute_dtype)))
    return (u.unflatten(-1, (hc, hs)) * x.unflatten(-1, (hc, hs))).mean(dim=-2)


def _make_inputs(num_tokens: int, dtype: torch.dtype):
    torch.manual_seed(0)
    x = torch.randn(num_tokens, HC_COUNT * HIDDEN_SIZE, dtype=dtype, device="cuda")
    w_down = (
        torch.randn(LOWRANK, HC_COUNT * HIDDEN_SIZE, dtype=dtype, device="cuda") * 0.02
    )
    w_up = (
        torch.randn(HC_COUNT * HIDDEN_SIZE, LOWRANK, dtype=dtype, device="cuda") * 0.02
    )
    return x, w_down, w_up


_TOLERANCES = {
    torch.bfloat16: dict(rtol=1e-2, atol=5e-3),
    torch.float16: dict(rtol=2e-3, atol=1e-3),
}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 4, 7, _FUSED_MIX_MAX_ROWS])
def test_fused_hc_mix_matches_reference(dtype, num_tokens):
    x, w_down, w_up = _make_inputs(num_tokens, dtype)
    assert fused_hc_mix_supported(x, w_down, w_up)
    out = fused_hc_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    ref = _reference_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    torch.testing.assert_close(out.to(torch.float64), ref, **_TOLERANCES[dtype])


def test_fused_hc_mix_no_less_accurate_than_eager():
    """The fused kernel (fp32 accumulation throughout) must not be farther
    from the fp64 reference than the eager bf16 chain it replaces."""
    x, w_down, w_up = _make_inputs(8, torch.bfloat16)
    ref = _reference_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    fused = fused_hc_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    eager = _reference_mix(
        x, w_down, w_up, HC_COUNT, HIDDEN_SIZE, compute_dtype=torch.bfloat16
    )
    fused_err = (fused.to(torch.float64) - ref).abs().max()
    eager_err = (eager.to(torch.float64) - ref).abs().max()
    assert fused_err <= eager_err * 1.5 + 1e-6


def test_fused_hc_mix_gate_rejects_prefill_rows():
    x, w_down, w_up = _make_inputs(_FUSED_MIX_MAX_ROWS + 1, torch.bfloat16)
    assert not fused_hc_mix_supported(x, w_down, w_up)



# Decode-row HC mixer plans (SM103 / SM107): the TC first GEMM + up/mean pair the attention-DP read runs
# (hc_mix_splitk.hc_mix_tc_gate), against the served plan. The push / swap / wide plans keep the served K split and
# epilogue statements, so they must be bitwise; TM64X2 splits K 8 ways (16 served), so it is checked to tolerance.
_DECODE_HC_ROWS = [68, 80, 96, 112, 128, 160, 224, 256]


def _sm10x() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 3), (10, 7))


def _decode_hc_inputs(rows: int):
    torch.manual_seed(rows)
    x = torch.randn(rows, HC_COUNT * HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    w_cat = (
        torch.randn(LOWRANK + HC_COUNT, HC_COUNT * HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda") * 0.02
    )
    w_up = torch.randn(HC_COUNT * HIDDEN_SIZE, LOWRANK, dtype=torch.bfloat16, device="cuda") * 0.02
    return x, w_cat, w_up


def _served_decode_hc(x, w_cat, w_up):
    from sglang.srt.layers.q38_dp.hc_tc_first import tc_first
    from sglang.srt.layers.q38_dp.hc_up_gate_mean import up_gate_mean

    low, gate = tc_first(x, w_cat, LOWRANK, HC_COUNT, inject_logit=True)
    return low, gate, up_gate_mean(low, w_up, x, HC_COUNT)


def _k3_tc_first(x, w_cat, tile, kmul):
    """hc_tm64.tc_first's SGLANG_Q38_HC_K3 branch (push reduce, `kmul` MMAs a stage) without the import-time key."""
    from sglang.srt.layers.q38_dp import hc_tm64

    rows, k = x.shape
    low = torch.empty((rows, LOWRANK), dtype=x.dtype, device=x.device)
    gate = torch.empty((rows, HC_COUNT), dtype=x.dtype, device=x.device)
    ptrs = (x.data_ptr(), w_cat.t().data_ptr(), low, gate.data_ptr())
    hc_tm64._launcher(HC_COUNT, LOWRANK, LOWRANK + HC_COUNT, k, True, ptrs, tile, push=True, kmul=kmul)(
        rows, *ptrs, ptrs[1], ptrs[1]
    )
    return low, gate


@pytest.mark.skipif(not _sm10x(), reason="tcgen05 HC mixer kernels: SM103 / SM107 only")
@pytest.mark.parametrize("rows", _DECODE_HC_ROWS)
def test_decode_hc_mixer_plans_match_served(rows):
    from sglang.kernels.ops.gemm.mid_rows import hc_r1c, hc_up_gate_swap
    from sglang.kernels.ops.gemm.mid_rows import hc_up_gate_mean as mr_ug
    from sglang.kernels.ops.gemm.mid_rows.hc_decode_tc_first import _TILE64X2
    from sglang.srt.layers.q38_dp import hc_tm64

    x, w_cat, w_up = _decode_hc_inputs(rows)
    low0, gate0, mixed0 = _served_decode_hc(x, w_cat, w_up)
    # The served plan itself against fp64: the gate is sanity for the comparisons below.
    ref = _reference_mix(x, w_cat[:LOWRANK], w_up, HC_COUNT, HIDDEN_SIZE)
    torch.testing.assert_close(mixed0.to(torch.float64), ref, **_TOLERANCES[torch.bfloat16])

    # K2 forms on the served low: bitwise.
    wide128 = mr_ug.hc_up_gate_mean(low0, w_up.t(), x, HC_COUNT, 32, wide=True, tm=128)
    assert torch.equal(wide128, mixed0), "up/mean `wide` tm128 (K3 / MIDW) differs from the served kernel"
    if rows <= 128:
        cap = hc_r1c.up_gate_mean_cap(low0, w_up, x, HC_COUNT)
        assert torch.equal(cap, mixed0), "R1C_K2=cap differs from the served up/mean"
        # What TM64X2 runs at 97..128 rows once UP_SWAP stops (two 64-row tiles).
        tm64 = mr_ug.hc_up_gate_mean(low0, w_up.t(), x, HC_COUNT, 32, tm=64)
        assert torch.equal(tm64, mixed0), "up/mean tm64 differs from the served tm128 kernel"
    if rows <= hc_up_gate_swap.MAX_ROWS:
        swap = hc_up_gate_swap.hc_up_gate_swap(low0, w_up, x, HC_COUNT)
        assert torch.equal(swap, mixed0), "UP_SWAP differs from the served up/mean"

    # K1 forms.
    if rows <= 128:
        low1, gate1 = hc_r1c.tc_first(x, w_cat, LOWRANK, HC_COUNT, inject_logit=True, plan="t128")
        assert torch.equal(low1, low0) and torch.equal(gate1, gate0), "R1C_K1=t128 differs from the served plan"
        # TM64X2 / K3 (8-way K split against the served 16-way): within one bf16 step.
        for low2, gate2 in (
            hc_tm64.tc_first(x, w_cat, LOWRANK, HC_COUNT, inject_logit=True, x2=True),
            _k3_tc_first(x, w_cat, _TILE64X2, 8),
        ):
            torch.testing.assert_close(low2.float(), low0.float(), rtol=1 / 128, atol=1e-3)
            torch.testing.assert_close(gate2.float(), gate0.float(), rtol=1 / 128, atol=1e-3)
    else:
        # MIDW at 129..256 rows: the served 48x8 plan with the push reduce, bitwise.
        low3, gate3 = hc_tm64.midw_tc_first(x, w_cat, LOWRANK, HC_COUNT, inject_logit=True)
        assert torch.equal(low3, low0) and torch.equal(gate3, gate0), "MIDW TC first differs from the served plan"
        # MIDW_T64 (64-row M tiles, same 8-way K split and order): bitwise.
        tile = (48, 8) if rows <= 192 else (80, 8)
        low4 = torch.empty_like(low0)
        gate4 = torch.empty_like(gate0)
        ptrs = (x.data_ptr(), w_cat.t().data_ptr(), low4, gate4.data_ptr())
        hc_tm64._launcher(HC_COUNT, LOWRANK, LOWRANK + HC_COUNT, x.shape[1], True, ptrs, tile, tm=64, push=True)(
            rows, *ptrs, ptrs[1], ptrs[1]
        )
        assert torch.equal(low4, low0) and torch.equal(gate4, gate0), "MIDW_T64 TC first differs from the served plan"
        # SGLANG_Q38_HC_MIDW_TILE plans (same 8-way K split): bitwise. Exactly the plans the key accepts.
        for bn, tm in hc_tm64.MIDW_TILES:
            low5 = torch.empty_like(low0)
            gate5 = torch.empty_like(gate0)
            ptrs = (x.data_ptr(), w_cat.t().data_ptr(), low5, gate5.data_ptr())
            hc_tm64._launcher(HC_COUNT, LOWRANK, LOWRANK + HC_COUNT, x.shape[1], True, ptrs, (bn, 8), tm=tm,
                              push=True)(rows, *ptrs, ptrs[1], ptrs[1])
            assert torch.equal(low5, low0) and torch.equal(gate5, gate0), f"MIDW_TILE {bn},{tm} differs"


@pytest.mark.skipif(not _sm10x(), reason="tcgen05 HC mixer kernels: SM103 / SM107 only")
@pytest.mark.parametrize("rows", [68, 80, 96])
def test_decode_hc_fold_up_swap_matches_served(rows):
    """SGLANG_Q38_HC_FOLD_UP_SWAP: the folded FFN read's up/mean on the deferred-rstd form, swap vs served tm64."""
    from sglang.kernels.ops.gemm.mid_rows import hc_up_gate_swap
    from sglang.kernels.ops.gemm.mid_rows import hc_up_gate_mean as mr_ug

    x, _, w_up = _decode_hc_inputs(rows)
    torch.manual_seed(rows + 1)
    low = (torch.randn(rows, LOWRANK, device="cuda") * 0.5).to(torch.bfloat16)
    rstd = torch.rand(-(-rows // 128) * 128, HC_COUNT, device="cuda") + 0.5
    served = mr_ug.hc_up_gate_mean(low, w_up.t(), x, HC_COUNT, mr_ug._BLOCK_H, tm=64, rstd=rstd)
    swap = hc_up_gate_swap.hc_up_gate_swap(low, w_up, x, HC_COUNT, rstd=rstd)
    assert torch.equal(swap, served), "fold up/mean swap differs from the served tm64 rstd kernel"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
