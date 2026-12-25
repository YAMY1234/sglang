"""The heads-to-tokens MXFP8 wo (quantize in place, copy-engine pull, one GEMM on the
full K) matches a plain MXFP8 GEMM of the gathered rows bitwise, and fp64 within the
MXFP8 error."""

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
    reason="NVLink peer copies on 4 Blackwell GPUs",
)


def _quant(x):
    from flashinfer import mxfp8_quantize

    return mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32)


def _weight(w):
    from flashinfer import block_scale_interleave, mxfp8_quantize

    n, k = w.shape
    q, s = mxfp8_quantize(w, is_sf_swizzled_layout=False, alignment=32)
    s = block_scale_interleave(s.view(torch.uint8).reshape(n, k // 32).contiguous())
    return q, s.contiguous()


def _mm(q, s, wq, ws):
    from flashinfer import mm_mxfp8

    return mm_mxfp8(
        q,
        wq.t(),
        s,
        ws,
        out_dtype=torch.bfloat16,
        use_8x4_sf_layout=False,
        backend="cutlass",
    )


def _worker(rank, port, tokens_list, errors):
    from sglang.kernels.ops.communication.sp_heads_to_tokens import (
        heads_to_tokens_matmul_mxfp8,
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
        gw = torch.Generator(device=dev).manual_seed(5)
        w = (torch.randn(N, WORLD * K, device=dev, generator=gw) * 0.02).bfloat16()
        wq, ws = _weight(w)
        # The full weight quantized at once holds exactly each rank's shard quantized
        # alone (32-blocks never cross a K block), so the numerics of wo do not change.
        sq, _ = _weight(w[:, rank * K : (rank + 1) * K].contiguous())
        assert torch.equal(wq[:, rank * K : (rank + 1) * K].contiguous(), sq)
        g = torch.Generator(device=dev).manual_seed(7 + rank)
        for tokens in tokens_list:
            rows = -(-tokens // WORLD)
            x = torch.zeros(rows * WORLD, K, device=dev, dtype=torch.bfloat16)
            x[:tokens] = torch.randn(tokens, K, device=dev, generator=g).bfloat16()
            got = heads_to_tokens_matmul_mxfp8(x, wq, ws, group)
            again = heads_to_tokens_matmul_mxfp8(x, wq, ws, group, chunks=2)
            third = heads_to_tokens_matmul_mxfp8(x, wq, ws, group, pull_stream="one")
            fourth = heads_to_tokens_matmul_mxfp8(x, wq, ws, group, pull_stream="main")
            xall = [torch.empty_like(x) for _ in range(WORLD)]
            dist.all_gather(xall, x)
            mine = slice(rank * rows, (rank + 1) * rows)
            xcat = torch.cat([p[mine] for p in xall], 1)
            q, s = _quant(xcat)
            ref = _mm(q, s, wq, ws)
            assert got.shape == (rows, N)
            assert torch.equal(got, ref), float((got == ref).float().mean())
            assert torch.equal(got, again), "chunks=2"
            assert torch.equal(got, third), "one copy stream"
            assert torch.equal(got, fourth), "pulls on the current stream"
            exact = xcat.double() @ w.double().t()
            rel = float((got.double() - exact).norm() / exact.norm())
            assert rel < 0.05, rel
            if (tokens - rank * rows) < rows:
                pad = max(tokens - rank * rows, 0)
                assert torch.equal(got[pad:], torch.zeros_like(got[pad:]))
        torch.cuda.synchronize()
        dist.destroy_process_group()
    except Exception as e:  # report to the parent, which fails the test
        errors.put(f"rank {rank}: {e!r}")
        raise


# 32768: the full 32K pass; 5001: an odd pass whose shards pad to 128 rows inside
# the source and whose last rank holds padding rows; 8192: the smallest pass of the
# sequence-parallel path, on the same workspace.
def test_matches_mxfp8_gemm_of_gathered_rows():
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
