"""CPU checks for the exact views handed to ExpertExchange."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from sglang.srt.eplb.online_rebalance import PickStatistics
from sglang.srt.layers.moe.ergo_expert_rebalance import online_layer


@pytest.mark.parametrize("localized", [False, True])
@torch.no_grad()
def test_expert_views(localized):
    local = 3

    def pair(n, k):
        w = torch.arange(local * n * k, dtype=torch.int8).view(local, n, k)
        if localized:
            w = w.view(local, 2, n // 2, k).transpose(0, 1).contiguous()
        sf = torch.arange(local * 2 * n, dtype=torch.int32).view(local, 2, n)
        return w, sf.transpose(1, 2)

    l1, l2 = pair(4, 8), pair(8, 4)
    gate = torch.arange(48).view(6, 8).bfloat16()
    bias = torch.arange(6).float()
    norm = torch.arange(48).view(6, 8).float()
    layer = online_layer(
        SimpleNamespace(
            experts=SimpleNamespace(mega_l1_weights=l1, mega_l2_weights=l2),
            gate_kernel=gate,
            router_bias=bias,
            expert_output_norm=SimpleNamespace(scale=norm),
        )
    )
    assert len(layer.tensors) == (6 if localized else 4)
    for t in layer.tensors:
        assert t.is_contiguous() and len(t) == local
        rows = t.view(local, -1).view(torch.uint8)
        rows[1].zero_()
    for w, sf in (l1, l2):
        experts = w.transpose(0, 1) if localized else w
        for t in (experts, sf):
            assert not t[1].any()
            assert t[0].any() and t[2].any()

    order = torch.tensor([3, 5, 1, 2, 4, 0])
    expected = [t[order] for t in (gate, bias, norm)]
    layer.permute_router(order)
    for actual, ref in zip((gate, bias, norm), expected):
        assert torch.equal(actual, ref)


def test_counter_wrap():
    with (
        patch("torch.distributed.get_world_size", return_value=1),
        patch("torch.cuda.Event"),
        patch("torch.empty_like", side_effect=lambda t, **kw: t.new_empty(t.shape)),
        patch(
            "torch.distributed.all_gather_into_tensor",
            side_effect=lambda dst, src, group: dst.copy_(src),
        ),
    ):
        stats = PickStatistics(1, 2, None, "cpu", dtype=torch.int32)
        stats.counters.copy_(torch.tensor([2**31 - 2, -2]))
        stats.snapshot()
        stats.picks.add_(3)
        stats.split()
        stats.picks.add_(32768 * 400)
        stats.gather()
        assert stats.host.tolist() == [[[3, 3], [13107200, 13107200]]]
