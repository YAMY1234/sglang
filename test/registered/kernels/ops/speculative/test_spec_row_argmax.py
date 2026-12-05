"""SGLANG_SPEC_ROW_ARGMAX: argmax_like_torch must equal torch.argmax bit for bit
(NaN first, lowest index on ties) at the H100 draft-extend shapes (vocab 248,320)."""

import pytest
import torch

from sglang.kernels.ops.speculative import row_argmax as ra

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

VOCAB = 248320


@pytest.mark.parametrize("rows", [1, 2, 7, 32, 63, 64, 65, 224])
@pytest.mark.parametrize("vocab", [VOCAB, 151936, 5000])
def test_matches_torch_random(rows, vocab):
    g = torch.Generator(device="cuda").manual_seed(rows * 7 + vocab)
    x = torch.randn(rows, vocab, device="cuda", generator=g)
    assert torch.equal(ra.argmax_like_torch(x), torch.argmax(x, dim=-1))


def test_ties_nan_inf_and_strided_rows():
    rows = 9
    x = torch.full((rows, VOCAB + 128), -1.0, device="cuda")[:, :VOCAB]
    x[0, 100] = x[0, 50000] = 3.0  # tie -> lower index
    x[1, 200000] = float("nan")  # NaN wins
    x[1, 5] = float("inf")
    x[2, 7] = float("nan")
    x[2, 3] = float("nan")  # first NaN wins
    x[3].fill_(float("-inf"))  # all -inf -> index 0
    x[4, 0] = -0.0
    x[4, 1] = 0.0  # -0.0 == +0.0 -> lower index
    x[4, 2:] = -5.0
    x[5, VOCAB - 1] = 10.0  # last column
    assert x.stride(0) == VOCAB + 128
    assert torch.equal(ra.argmax_like_torch(x), torch.argmax(x, dim=-1))


def test_not_applicable_falls_back():
    x16 = torch.randn(4, 1000, device="cuda", dtype=torch.bfloat16)
    assert ra.argmax_like_torch(x16) is None
    assert torch.equal(ra.spec_row_argmax(x16, "test"), torch.argmax(x16, dim=-1))


@pytest.mark.parametrize("cfg", ["1024,2,4096,4", "4096,8,16384,8", "8192,8,8192,8"])
def test_config_override(monkeypatch, cfg):
    monkeypatch.setattr(ra, "_SPEC_ROW_ARGMAX_CONFIG", ra._parse_config(cfg))
    for rows in (1, 8, 64, 65, 200):
        x = torch.randn(rows, VOCAB, device="cuda")
        assert torch.equal(ra.argmax_like_torch(x), torch.argmax(x, dim=-1))


def test_parse_config_rejects_bad_values():
    default = ra._parse_config(None)
    assert ra._parse_config("1,2,3") == default
    assert ra._parse_config("1000,4,8192,8") == default
    assert ra._parse_config("1024,4,8192,8") == ((1024, 4), (8192, 8))
