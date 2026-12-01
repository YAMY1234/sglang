"""SGLANG_HICACHE_MAMBA_HOST_8BIT: 8-bit host copies of the Mamba temporal state.

Backup quantizes on the device before the copy out and load dequantizes after the copy in;
conv and side-state rows stay exact and slots outside the transfer stay untouched.
"""

import math
import sys
import unittest.mock
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.mem_cache.pool_host import mamba_host_8bit
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Mamba transfer kernel tests require CUDA."
)

DEVICE = "cuda"
LAYERS, SLOTS = 2, 6
STATE = (2, 128, 128)  # heads, V, K
MU, QMAX = 255.0, 127


def reference_round_trip(x):
    # The study's mulaw_kch (results/ckpt8): mu-law codes, bf16 absmax over V.
    xf = x.float()
    amax = xf.abs().amax(dim=-2, keepdim=True).clamp(min=1e-30)
    amax = amax.to(torch.bfloat16).float()
    c = math.log1p(MU)
    y = torch.sign(xf) * torch.log1p(MU * (xf.abs() / amax).clamp(max=1.0)) / c
    q = torch.round(y * QMAX).clamp(-QMAX, QMAX)
    return (torch.sign(q) * amax * torch.expm1(q.abs() / QMAX * c) / MU).to(x.dtype)


def make_host(kind, layout, with_extra=True):
    pool = object.__new__(MambaPool)
    pool.mamba_layer_ids = [3, 9]
    if kind == "strided":
        temporal = torch.empty(
            SLOTS, LAYERS, *STATE, device=DEVICE, dtype=torch.float16
        )
        temporal = temporal.transpose(0, 1)
    else:
        temporal = torch.empty(
            LAYERS, SLOTS, *STATE, device=DEVICE, dtype=torch.float16
        )
    conv = torch.empty(LAYERS, SLOTS, 64, 4, device=DEVICE, dtype=torch.bfloat16)
    extra = torch.arange(SLOTS * 8, device=DEVICE).reshape(SLOTS, 8)
    sibling = SimpleNamespace(
        iter_transfer_state_entries=lambda: iter((("extra", extra, None, None),))
    )
    pool._slot_siblings = (sibling,) if with_extra else ()
    pool.mamba_cache = MambaPool.State(conv=[conv], temporal=temporal)
    (info,) = pool.get_device_pool_infos()
    host = MambaPoolHost(
        info.buffer_info,
        host_to_device_ratio=2,
        host_size=0,
        device_capacity=SLOTS,
        layout=layout,
    )
    return pool, host, temporal, conv, extra


def fill(temporal, conv):
    g = torch.Generator(device=DEVICE).manual_seed(0)
    x = torch.randn(temporal.shape, device=DEVICE, generator=g)
    tail = torch.exp(1.5 * torch.randn(temporal.shape, device=DEVICE, generator=g))
    temporal.copy_(x * tail * 0.01)
    temporal[:, 1, 0, :, 5] = 0  # an all-zero (head, K) channel
    conv.copy_(torch.randn(conv.shape, device=DEVICE, generator=g))


@pytest.mark.parametrize(
    "layout,io_backend",
    [
        ("page_first", "kernel"),
        ("page_first_direct", "kernel"),
        ("page_first_direct", "direct"),
    ],
)
@pytest.mark.parametrize("kind", ["dense", "strided"])
def test_host_8bit_round_trip(layout, io_backend, kind):
    with unittest.mock.patch.object(mamba_host_8bit, "ENABLED", True):
        pool, host, temporal, conv, extra = make_host(kind, layout)
    try:
        packed = math.prod(STATE) + math.prod(STATE) // STATE[-2] * 2
        assert host.host_8bit and host.temporal_buffer.dtype == torch.uint8
        assert host.temporal_buffer.shape == (host.size, LAYERS, 1, packed)
        assert host.size_per_token == LAYERS * (packed + 64 * 4 * 2) + 8 * 8

        index_device = "cpu" if io_backend == "direct" else DEVICE
        device_indices = torch.tensor([1, 4], device=index_device)
        host_indices = torch.tensor([0, 2], device=index_device)
        fill(temporal, conv)
        expected = reference_round_trip(temporal[:, device_indices])
        conv_expected = conv[:, device_indices].clone()
        extra_expected = extra[device_indices].clone()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            host.backup_from_device_all_layer(
                pool, host_indices, device_indices, io_backend
            )
        stream.synchronize()
        for buffer in (temporal, conv, extra):
            buffer.zero_()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for layer in range(LAYERS):
                host.load_to_device_per_layer(
                    pool, host_indices, device_indices, layer, io_backend
                )
        stream.synchronize()

        restored = temporal[:, device_indices]
        assert torch.equal(restored, expected)
        assert not torch.count_nonzero(restored[:, 0, 0, :, 5])
        assert not torch.count_nonzero(temporal[:, [0, 2, 3, 5]])
        assert torch.equal(conv[:, device_indices], conv_expected)
        assert torch.equal(extra[device_indices], extra_expected)
    finally:
        host.destroy()


def test_host_8bit_error_and_no_sync():
    with unittest.mock.patch.object(mamba_host_8bit, "ENABLED", True):
        # side-state rows use blocking copies by design; leave them out here
        pool, host, temporal, conv, _ = make_host("dense", "page_first", False)
    try:
        device_indices = torch.tensor([0, 3, 5], device=DEVICE)
        host_indices = torch.tensor([1, 4, 7], device=DEVICE)
        fill(temporal, conv)
        original = temporal[:, device_indices].float()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        torch.cuda.set_sync_debug_mode("error")
        try:
            with torch.cuda.stream(stream):
                host.backup_from_device_all_layer(
                    pool, host_indices, device_indices, "kernel"
                )
                temporal.zero_()
                for layer in range(LAYERS):
                    host.load_to_device_per_layer(
                        pool, host_indices, device_indices, layer, "kernel"
                    )
        finally:
            torch.cuda.set_sync_debug_mode("default")
        stream.synchronize()
        rel = (temporal[:, device_indices].float() - original).norm() / original.norm()
        # measured on real Qwen3.8 checkpoints: 0.0082-0.0088
        assert rel < 0.02, rel
    finally:
        host.destroy()


def test_host_8bit_off_keeps_device_dtype():
    with unittest.mock.patch.object(mamba_host_8bit, "ENABLED", False):
        _, host, temporal, _, _ = make_host("dense", "page_first")
    try:
        assert not host.host_8bit
        assert host.temporal_buffer.dtype == temporal.dtype
        assert host.temporal_buffer.shape[3:] == STATE
    finally:
        host.destroy()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
