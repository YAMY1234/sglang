"""The MXFP8 GEMM + multicast reduce-scatter matches a plain MXFP8 GEMM per rank plus the sum of the partials."""

import os
import socket
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.runtime_context import get_platform
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

WORLD = 4
N, K = 8192, 2048

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or not get_platform().is_blackwell
    or torch.cuda.device_count() < WORLD,
    reason="NVLink multicast reduce-scatter on 4 Blackwell GPUs",
)


def _quant(x):
    from flashinfer import mxfp8_quantize

    return mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32)


def _weight(w):
    from flashinfer import block_scale_interleave, mxfp8_quantize

    q, s = mxfp8_quantize(w, is_sf_swizzled_layout=False, alignment=32)
    s = block_scale_interleave(s.view(torch.uint8).reshape(N, K // 32).contiguous())
    return q, s.contiguous()


def _worker(rank, port, tokens_list, errors):
    from flashinfer import mm_mxfp8

    from sglang.kernels.ops.communication.sp_collective_gemm import (
        matmul_reduce_scatter_mxfp8,
    )
    from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
        sp_collective_gemm_workspace,
    )

    try:
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=WORLD,
            device_id=dev,
        )
        group = dist.group.WORLD
        g = torch.Generator(device=dev).manual_seed(7 + rank)
        w = (torch.randn(N, K, device=dev, generator=g) * 0.02).bfloat16()
        wq, ws = _weight(w)
        for tokens in tokens_list:
            rows = -(-tokens // WORLD)
            x = torch.zeros(rows * WORLD, K, device=dev, dtype=torch.bfloat16)
            x[:tokens] = torch.randn(tokens, K, device=dev, generator=g).bfloat16()
            got = matmul_reduce_scatter_mxfp8(
                x,
                wq,
                ws,
                group,
                quantize=_quant,
                workspace=sp_collective_gemm_workspace,
            )
            again = matmul_reduce_scatter_mxfp8(
                x,
                wq,
                ws,
                group,
                quantize=_quant,
                workspace=sp_collective_gemm_workspace,
            )
            q, s = _quant(x)
            part = mm_mxfp8(
                q,
                wq.t(),
                s,
                ws,
                out_dtype=torch.bfloat16,
                use_8x4_sf_layout=False,
                backend="cutlass",
            )
            parts = [torch.empty_like(part) for _ in range(WORLD)]
            dist.all_gather(parts, part)
            mine = slice(rank * rows, (rank + 1) * rows)
            ref = sum(p[mine].float() for p in parts)
            assert got.shape == (rows, N)
            assert torch.equal(got, again), "not deterministic"
            torch.testing.assert_close(
                got.float(),
                ref.bfloat16().float(),
                rtol=2**-6,
                atol=2**-6 * float(ref.abs().mean()),
            )
            rel = float((got.float() - ref).norm() / ref.norm())
            assert rel < 1e-2, rel
            if (tokens - rank * rows) < rows:
                pad = max(tokens - rank * rows, 0)
                assert torch.equal(got[pad:], torch.zeros_like(got[pad:]))
        dist.destroy_process_group()
    except Exception as e:  # report to the parent, which fails the test
        errors.put(f"rank {rank}: {e!r}")
        raise


# 32768: the full 32K pass; 5001: an odd pass whose last rank holds padding rows
# (shard padding to the MMA tile inside each rank's range); 2048: a smaller M on
# the same workspace.
def test_matches_mxfp8_gemm_plus_sum():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    errors = ctx.SimpleQueue()
    procs = [
        ctx.Process(target=_worker, args=(r, port, (32768, 5001, 2048), errors))
        for r in range(WORLD)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(600)
    msgs = []
    while not errors.empty():
        msgs.append(errors.get())
    assert not msgs, msgs
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
