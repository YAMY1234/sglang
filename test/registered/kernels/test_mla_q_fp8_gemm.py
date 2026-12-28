import os
import sys

import pytest
import torch

os.environ["SGLANG_ROPEQUANT_IMPL"] = "triton"  # the served rope/quantize form; the FP8-q form needs it

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=300, stage="base-b-kernel-unit", runner_config="1-gpu-small")

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
    pytest.skip("SGLANG_MLA_Q_FP8_GEMM needs an sm_10x GPU", allow_module_level=True)

from sglang.kernels.ops.attention import mla_q_fp8_gemm as G  # noqa: E402
from sglang.kernels.ops.attention.utils import (  # noqa: E402
    mla_quantize_and_rope_for_fp8,
)

DEVICE = torch.device("cuda")
ARCH = G.arch_key(*torch.cuda.get_device_capability())
ROWS = [1, 257, 1024, 5003, 16384]
_RUNNERS = {}


def runner(tactic):
    if tactic.name not in _RUNNERS:
        _RUNNERS[tactic.name] = G.MlaQFp8GemmRunner(tactic, ARCH)
    return _RUNNERS[tactic.name]


def assert_bytes_equal(got, ref):
    g, r = got.view(torch.uint8), ref.view(torch.uint8)
    diff = (g != r).nonzero()
    assert diff.numel() == 0, f"{diff.shape[0]} differing bytes, first at {diff[:4].tolist()}"


@pytest.mark.parametrize("tactic", G.TACTICS[ARCH], ids=lambda t: t.name)
@pytest.mark.parametrize("rows", ROWS)
def test_q_bytes_equal_today(tactic, rows):
    data = G._dummy_inputs(rows, DEVICE, seed=rows)
    assert_bytes_equal(G.new_pair(runner(tactic), *data), G.today_pair(*data))


def test_variable_rows_one_compile(monkeypatch):
    r = runner(G.TACTICS[ARCH][0])

    def no_compile(*args, **kwargs):
        raise AssertionError("recompiled for a new row count")

    monkeypatch.setattr(G.cute, "compile", no_compile)
    for rows in (4096, 1, 3001, 16384, 1024):
        data = G._dummy_inputs(rows, DEVICE, seed=7 * rows)
        assert_bytes_equal(G.new_pair(r, *data), G.today_pair(*data))


def test_fp8_q_rope_only_and_k():
    rows = 3001
    q, w_kc, k_nope, k_rope, cos_sin, pos = G._dummy_inputs(rows, DEVICE, seed=3)
    q_nope, q_pe = q.split([G.K_DIM, 64], dim=-1)
    q_nope_out = torch.bmm(q_nope.transpose(0, 1), w_kc).transpose(0, 1)
    ref_q, ref_kn, ref_kr = mla_quantize_and_rope_for_fp8(
        q_nope_out, q_pe, k_nope, k_rope, pos, cos_sin, False, 512, 64
    )

    sentinel = torch.full((rows, 64, 576), 0x5A, dtype=torch.uint8, device=DEVICE)
    q_fp8 = sentinel.clone().view(torch.float8_e4m3fn)
    out, kn, kr = mla_quantize_and_rope_for_fp8(
        q_fp8, q_pe, k_nope, k_rope, pos, cos_sin, False, 512, 64, need_k=False
    )
    assert out.data_ptr() == q_fp8.data_ptr() and kn is None and kr is None
    assert_bytes_equal(out[..., :512], sentinel.view(torch.float8_e4m3fn)[..., :512])
    assert_bytes_equal(out[..., 512:], ref_q[..., 512:])

    q_fp8 = sentinel.clone().view(torch.float8_e4m3fn)
    _, kn, kr = mla_quantize_and_rope_for_fp8(
        q_fp8, q_pe, k_nope, k_rope, pos, cos_sin, False, 512, 64
    )
    assert_bytes_equal(kn, ref_kn)
    assert_bytes_equal(kr, ref_kr)


def test_autotune_engages():
    line = G.autotune(8192, DEVICE)
    assert line.startswith("MLA_Q_FP8_GEMM ENGAGED sm_") and "bytes=equal" in line, line
    assert G.RUNNER is not None
    G.RUNNER = None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
