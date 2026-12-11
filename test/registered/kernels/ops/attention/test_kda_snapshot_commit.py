"""A KDA commit preserves its landed source and writes another persistent slot.

The ReplaySSM rings remain in the original logical-slot space; persistent slots
may exceed that space. Compare all served fold implementations with the existing
in-place Triton fold, including conv rollback, padding, and tracking snapshots.
"""

from types import SimpleNamespace

import pytest
import torch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")

if not torch.cuda.is_available():
    pytest.skip("KDA snapshot commit needs CUDA", allow_module_level=True)

from sglang.kernels.ops.attention.linear import (
    kda_replayssm_spec_decode as fold,
)
from sglang.srt.environ import envs


@pytest.mark.parametrize("kernel", ["triton", "fast", "f6"])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("track", [False, True])
@pytest.mark.parametrize("destination_mode", ["vector", "map", "vector_publish"])
def test_preserve_source_commit_to_other_slot(monkeypatch, kernel, index_dtype, track, destination_mode):
    if kernel != "triton" and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("CUDA row folds use Blackwell f32x2 instructions")
    torch.manual_seed(8)
    dev = "cuda"
    layers, physical_slots, logical_slots, heads, dim, ring_len = 2, 10, 4, 2, 128, 8
    initial = torch.randn(layers, physical_slots, heads, dim, dim, device=dev)
    rawv = torch.randn(
        layers, logical_slots, heads, ring_len, dim, device=dev, dtype=torch.bfloat16
    )
    rawk = torch.randn_like(rawv)
    gates = -torch.rand(layers, logical_slots, heads, ring_len, dim, device=dev)
    beta = torch.rand(layers, logical_slots, heads, ring_len, device=dev)
    source = torch.tensor([3, 5, -1], device=dev, dtype=index_dtype)
    destination = torch.tensor([6, 7, -1], device=dev, dtype=index_dtype)
    ring = torch.tensor([2, 1, -1], device=dev, dtype=index_dtype)
    accepted = torch.tensor([1, 5, 2], device=dev, dtype=index_dtype)
    track_slots = (
        torch.tensor([8, 9, -1], device=dev, dtype=index_dtype) if track else None
    )
    track_steps = (
        torch.tensor([0, 2, -1], device=dev, dtype=index_dtype) if track else None
    )

    # The unchanged fold uses physical slots for both state and rings. Construct
    # its equivalent inputs explicitly so a wrong logical/physical gather fails.
    reference_rings = []
    for tensor in (rawv, rawk, gates, beta):
        expanded = tensor.new_zeros(layers, physical_slots, *tensor.shape[2:])
        expanded[:, 3] = tensor[:, 2]
        expanded[:, 5] = tensor[:, 1]
        reference_rings.append(expanded)
    reference = initial.clone()
    monkeypatch.setattr(fold, "_K31HT_FOLD_F6", False)
    with envs.SGLANG_OPT_KDA_REPLAYSSM_FAST_FOLD.override(False):
        fold.commit_kda_replayssm_spec_all_layers(
            reference,
            *reference_rings,
            source,
            accepted,
            ring_len,
            heads,
            mamba_track_indices=track_slots,
            mamba_steps_to_track=track_steps,
            null_block_id=-1,
        )
    expected = initial.clone()
    expected[:, 6] = reference[:, 3]
    expected[:, 7] = reference[:, 5]
    if track:
        expected[:, 8:10] = reference[:, 8:10]

    conv = torch.randn(layers, physical_slots, 3, 12, device=dev, dtype=torch.bfloat16)
    window = torch.randn(layers, 3, ring_len, 3, 12, device=dev, dtype=torch.bfloat16)
    expected_conv = conv.clone()
    expected_conv[:, 6] = window[:, 0, 0]
    expected_conv[:, 7] = window[:, 1, 4]
    if track:
        expected_conv[:, 8] = window[:, 0, 0]
        expected_conv[:, 9] = window[:, 1, 2]
    state = SimpleNamespace(
        temporal=initial.clone(),
        replayssm_rawv=rawv,
        replayssm_rawk=rawk,
        replayssm_g=gates,
        replayssm_beta=beta,
        conv=[conv],
        intermediate_conv_window=[window],
    )
    destination_kwargs = {"dst_state_batch_indices": destination}
    if destination_mode != "vector":
        read_map = torch.tensor([0, 5, 3, 8, -1], dtype=torch.int64, device=dev)
        write_map = torch.tensor([0, 7, 6, 8, -1], dtype=torch.int64, device=dev)
        if destination_mode == "map":
            destination_kwargs = {"dst_state_map": write_map, "commit_read_map": read_map}
        else:
            destination_kwargs["commit_read_map"] = read_map
    monkeypatch.setattr(fold, "_K31HT_FOLD_F6", kernel == "f6")
    if kernel == "f6":
        from sglang.kernels.ops.attention.linear.k31ht_kda_fold_f6 import STATS

        engaged_before = STATS["engaged"]
    with envs.SGLANG_OPT_KDA_REPLAYSSM_FAST_FOLD.override(kernel == "fast"):
        fold.commit_kda_replayssm_after_verify(
            spec_state=state,
            state_batch_indices=source,
            ring_state_batch_indices=ring,
            accept_lens=accepted,
            last_correct_step_indices=accepted - 1,
            mamba_track_indices=track_slots,
            mamba_steps_to_track=track_steps,
            null_block_id=-1,
            **destination_kwargs,
        )
    if kernel == "f6":
        assert STATS["engaged"] == engaged_before + 1, "F6 must execute, not decline"
    assert torch.equal(state.temporal, expected)
    assert torch.equal(state.temporal[:, 3], initial[:, 3])
    assert torch.equal(state.temporal[:, 5], initial[:, 5])
    assert torch.equal(state.conv[0], expected_conv)
    if destination_mode != "vector":
        assert torch.equal(read_map, write_map)


@pytest.mark.parametrize("dim", [4608, 9216])
@pytest.mark.parametrize("destination_mode", ["map", "vector_publish"])
def test_c4_commit_destination_publication(dim, destination_mode):
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("C4's existing dispatch contract is SM107")
    from sglang.kernels.ops.mamba.k31ht_conv_c4 import c4_try

    torch.manual_seed(17)
    conv = torch.randn(2, 8, 3, dim, device="cuda", dtype=torch.bfloat16)
    initial = conv.clone()
    windows = torch.randn(2, 2, 6, 3, dim, device="cuda", dtype=torch.bfloat16)
    logical = torch.tensor([2, 1], device="cuda", dtype=torch.int32)
    physical = torch.tensor([6, 7], device="cuda", dtype=torch.int32)
    last = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    read_map = torch.tensor([0, 5, 3], device="cuda", dtype=torch.int64)
    write_map = torch.tensor([0, 7, 6], device="cuda", dtype=torch.int64)
    kwargs = {"commit_read_map": read_map}
    if destination_mode == "map":
        kwargs["dst_state_map"] = write_map
        indices = logical
    else:
        kwargs["logical_state_indices"] = logical
        indices = physical
    assert c4_try(conv, windows, indices, last, **kwargs), "C4 must execute"
    expected = initial.clone()
    expected[:, 6] = windows[:, 0, 0]
    expected[:, 7] = windows[:, 1, 4]
    assert torch.equal(conv, expected)
    assert torch.equal(read_map, write_map)
