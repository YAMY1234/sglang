"""SGLANG_ERGO_DECODE_SLICES against the replicated decode path, on 4 GPUs in CUDA graphs.

A chain of LAYERS blocks with random weights, each: a row-parallel projection (as wo) and
the attention blend, then the shared expert (column / row parallel), a routed stand-in on
this rank's rows and the MoE output norm. Replicated path: the group's all-reduce, then the
Triton norm kernels on every row, with shared and routed packed into one all-reduce (the
decode's code). Sliced path: ergo_decode_slices. Both against an FP32 reference; the sliced
path's error must be no worse than the replicated one's, at every decode graph size, full
and with padding rows; so must the sliced path with the shared rows reduced on a side stream
(SGLANG_ERGO_DECODE_SLICES=2). Also prints us per layer of the collective + norm part of both paths.
"""

import json
import os
import socket
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.runtime_context import get_platform
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=300, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

WORLD = 4
H = 8192
SHARED = 8192
LAYERS = 3
EPS = 1e-5
# The decode's CUDA graph batch sizes (cuda-graph-max-bs-decode 96), 8 verify rows each.
GRAPH_BS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32)
GRAPH_BS += (40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96)
ROWS_PER_REQ = 8

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or not get_platform().is_blackwell
    or torch.cuda.device_count() < WORLD,
    reason="NVLink multicast on 4 Blackwell GPUs",
)


def _layer_weights(layer, dev):
    g = torch.Generator(device=dev).manual_seed(100 + layer)
    w = lambda *s, scale: (torch.randn(*s, device=dev, generator=g) * scale).bfloat16()
    norm = lambda: 1.0 + 0.1 * torch.randn(H, device=dev, generator=g)
    coefficient = lambda: torch.sigmoid(torch.randn(H, device=dev, generator=g))
    bc1, bc2 = coefficient(), coefficient()
    return dict(
        wo=w(H, H, scale=H**-0.5),
        up=w(H, SHARED, scale=H**-0.5),
        down=w(SHARED, H, scale=SHARED**-0.5),
        routed=w(H, H, scale=H**-0.5),
        attn_norm=norm(),
        attn_bc=bc1,
        attn_rc=torch.sqrt(1 - bc1 * bc1),
        ffn_norm=norm(),
        shared_norm=norm(),
        post_ffn_norm=norm(),
        ffn_bc=bc2,
        ffn_rc=torch.sqrt(1 - bc2 * bc2),
        next_norm=norm(),
    )


def _rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def _reference(x, residual, weights):
    """FP32 everywhere, sums exact in FP32, no intermediate rounding."""
    x = x.float()
    for w in weights:
        a = x @ w["wo"].float()
        residual = w["attn_bc"] * _rms(a, w["attn_norm"]) + w["attn_rc"] * residual
        f = _rms(residual, w["ffn_norm"])
        shared = torch.relu(f @ w["up"].float()).pow(2) @ w["down"].float()
        routed = f @ w["routed"].float()
        branch = routed + _rms(shared, w["shared_norm"])
        residual = w["ffn_bc"] * _rms(branch, w["post_ffn_norm"]) + w["ffn_rc"] * residual
        x = _rms(residual, w["next_norm"])
    return x, residual


def _worker(rank, port, out_q, errors):
    try:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(WORLD), LOCAL_RANK=str(rank))
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        from sglang.kernels.ops.activation.activation import relu2
        from sglang.kernels.ops.communication.ergo_decode_slices import DecodeSlices
        from sglang.kernels.ops.layernorm.ergo_norm_residual import (
            ergo_moe_out_norm_residual_norm,
            ergo_norm_residual_norm,
        )
        from sglang.kernels.ops.moe.ergo import pack_shared_routed
        from sglang.srt.distributed import parallel_state as ps

        ps.init_distributed_environment(
            world_size=WORLD, rank=rank, local_rank=rank, backend="nccl"
        )
        group = ps.init_model_parallel_group(
            [list(range(WORLD))], rank, "nccl", group_name="decode_slices_test"
        )
        max_rows = max(GRAPH_BS) * ROWS_PER_REQ
        slices = DecodeSlices(group, H, max_rows)
        weights = [_layer_weights(layer, dev) for layer in range(LAYERS)]
        k = slice(rank * (H // WORLD), (rank + 1) * (H // WORLD))
        n = slice(rank * (SHARED // WORLD), (rank + 1) * (SHARED // WORLD))
        shards = [
            dict(wo=w["wo"][k].contiguous(), up=w["up"][:, n].contiguous(),
                 down=w["down"][n].contiguous())
            for w in weights
        ]

        def replicated(x, residual):
            for w, s in zip(weights, shards):
                a = group.all_reduce(x[:, k] @ s["wo"])
                residual, f = ergo_norm_residual_norm(
                    a, residual, branch_norm_weight=w["attn_norm"],
                    branch_coefficient=w["attn_bc"], residual_coefficient=w["attn_rc"],
                    next_norm_weight=w["ffn_norm"], eps=EPS,
                )
                shared = relu2(f @ s["up"], fast_math=False) @ s["down"]
                rows = f.shape[0] // WORLD
                routed = f[rank * rows : (rank + 1) * rows] @ w["routed"]
                combined = shared.new_empty((2 * f.shape[0], H))
                pack_shared_routed(combined, shared, routed, rank * rows)
                combined = group.all_reduce(combined)
                residual, x = ergo_moe_out_norm_residual_norm(
                    combined[: f.shape[0]], combined[f.shape[0] :], residual,
                    shared_norm_weight=w["shared_norm"],
                    branch_norm_weight=w["post_ffn_norm"],
                    branch_coefficient=w["ffn_bc"], residual_coefficient=w["ffn_rc"],
                    next_norm_weight=w["next_norm"], eps=EPS,
                )
            return x, residual

        def sliced(x, residual, aside=False):
            num_rows = x.shape[0]
            own = slices.own_rows(num_rows)
            partial = slices.partial[:num_rows]
            residual = residual[own]
            for w, s in zip(weights, shards):
                torch.mm(x[:, k], s["wo"], out=partial)
                residual, f = slices.reduce_norm_gather(
                    num_rows, residual, branch_norm_weight=w["attn_norm"],
                    branch_coefficient=w["attn_bc"], residual_coefficient=w["attn_rc"],
                    next_norm_weight=w["ffn_norm"], eps=EPS,
                )
                torch.mm(relu2(f @ s["up"], fast_math=False), s["down"], out=partial)
                shared_rows = slices.reduce_aside(num_rows) if aside else None
                routed = f[own] @ w["routed"]
                if aside:
                    slices.join()
                residual, x = slices.reduce_norm_gather(
                    num_rows, residual, routed=routed, shared_rows=shared_rows,
                    shared_norm_weight=w["shared_norm"],
                    branch_norm_weight=w["post_ffn_norm"],
                    branch_coefficient=w["ffn_bc"], residual_coefficient=w["ffn_rc"],
                    next_norm_weight=w["next_norm"], eps=EPS,
                )
            return x.clone(), residual

        def capture(fn, *static_inputs):
            stream = torch.cuda.Stream()
            graph = torch.cuda.CUDAGraph()
            with group.graph_capture(stream=stream):
                fn(*static_inputs)  # warm-up: JIT builds, plan caches
                torch.cuda.synchronize()
                with torch.cuda.graph(graph, stream=stream):
                    out = fn(*static_inputs)
            torch.cuda.synchronize()
            dist.barrier()
            return graph, out

        rel = lambda y, ref: float((y.float() - ref).norm() / ref.norm())
        g = torch.Generator(device=dev).manual_seed(1)  # the same inputs on every rank
        results = []
        for bs in GRAPH_BS:
            num_rows = bs * ROWS_PER_REQ
            x_in = torch.empty(num_rows, H, device=dev, dtype=torch.bfloat16)
            res_in = torch.empty(num_rows, H, device=dev, dtype=torch.float32)
            g_rep, (x_rep, res_rep) = capture(replicated, x_in, res_in)
            g_sl, (x_sl, res_sl_own) = capture(sliced, x_in, res_in)
            g_as, (x_as, res_as_own) = capture(sliced, x_in, res_in, True)
            for real_reqs in sorted({bs, max(bs - 1, 1)}):
                real = real_reqs * ROWS_PER_REQ
                residual0 = torch.randn(num_rows, H, device=dev, generator=g)
                residual0[real:] = 0
                x0 = _rms(residual0, 1.0 + 0.1 * torch.randn(H, device=dev, generator=g))
                x_in.copy_(x0.bfloat16())
                res_in.copy_(residual0)
                g_rep.replay()
                g_as.replay()
                torch.cuda.synchronize()
                res_as = torch.empty_like(res_in)
                dist.all_gather_into_tensor(res_as, res_as_own.contiguous())
                g_sl.replay()
                torch.cuda.synchronize()
                res_sl = torch.empty_like(res_in)
                dist.all_gather_into_tensor(res_sl, res_sl_own.contiguous())
                x_sl_once, res_sl_once = x_sl.clone(), res_sl.clone()
                g_sl.replay()
                torch.cuda.synchronize()
                dist.all_gather_into_tensor(res_sl, res_sl_own.contiguous())
                assert torch.equal(x_sl, x_sl_once) and torch.equal(res_sl, res_sl_once), (
                    "not deterministic"
                )
                ref_x, ref_res = _reference(x_in[:real], res_in[:real], weights)
                r = dict(
                    bs=bs, rows=num_rows, real_rows=real,
                    rep_x=rel(x_rep[:real], ref_x), sl_x=rel(x_sl[:real], ref_x),
                    rep_res=rel(res_rep[:real], ref_res), sl_res=rel(res_sl[:real], ref_res),
                    sl_vs_rep_x=rel(x_sl[:real], x_rep[:real].float()),
                    aside_x=rel(x_as[:real], ref_x),
                    aside_res=rel(res_as[:real], ref_res),
                )
                assert torch.isfinite(x_sl[:real]).all() and torch.isfinite(res_sl[:real]).all()
                # no worse than the replicated path, up to 2 % of its own error
                assert r["sl_x"] <= 1.02 * r["rep_x"] + 1e-6, r
                assert r["sl_res"] <= 1.02 * r["rep_res"] + 1e-6, r
                assert r["aside_x"] <= 1.02 * r["rep_x"] + 1e-6, r
                assert r["aside_res"] <= 1.02 * r["rep_res"] + 1e-6, r
                results.append(r)
            del g_rep, g_sl, g_as

        # us per layer of the collective + norm part alone, at the decode's 88 and 96 requests
        timings = []
        for bs in (88, 96):
            num_rows = bs * ROWS_PER_REQ
            rows = num_rows // WORLD
            w = weights[0]
            a = torch.randn(num_rows, H, device=dev, generator=g).bfloat16()
            shared = torch.randn(num_rows, H, device=dev, generator=g).bfloat16()
            routed = torch.randn(rows, H, device=dev, generator=g).bfloat16()
            res_full = torch.randn(num_rows, H, device=dev, generator=g)
            res_own = res_full[slices.own_rows(num_rows)].contiguous()
            slices.partial[:num_rows].copy_(a)

            def rep_part():
                residual, f = ergo_norm_residual_norm(
                    group.all_reduce(a), res_full, branch_norm_weight=w["attn_norm"],
                    branch_coefficient=w["attn_bc"], residual_coefficient=w["attn_rc"],
                    next_norm_weight=w["ffn_norm"], eps=EPS,
                )
                combined = shared.new_empty((2 * num_rows, H))
                pack_shared_routed(combined, shared, routed, rank * rows)
                combined = group.all_reduce(combined)
                return ergo_moe_out_norm_residual_norm(
                    combined[:num_rows], combined[num_rows:], residual,
                    shared_norm_weight=w["shared_norm"], branch_norm_weight=w["post_ffn_norm"],
                    branch_coefficient=w["ffn_bc"], residual_coefficient=w["ffn_rc"],
                    next_norm_weight=w["next_norm"], eps=EPS,
                )

            def sl_part():
                residual, _ = slices.reduce_norm_gather(
                    num_rows, res_own, branch_norm_weight=w["attn_norm"],
                    branch_coefficient=w["attn_bc"], residual_coefficient=w["attn_rc"],
                    next_norm_weight=w["ffn_norm"], eps=EPS,
                )
                return slices.reduce_norm_gather(
                    num_rows, residual, routed=routed, shared_norm_weight=w["shared_norm"],
                    branch_norm_weight=w["post_ffn_norm"], branch_coefficient=w["ffn_bc"],
                    residual_coefficient=w["ffn_rc"], next_norm_weight=w["next_norm"], eps=EPS,
                )

            default_threads = slices.threads
            arms = [("replicated", rep_part, default_threads)]
            arms += [(f"sliced_{t}", sl_part, t) for t in (256, 512, 1024)]
            for name, fn, threads in arms * 2:
                slices.threads = threads
                calls = 16
                graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream()
                with group.graph_capture(stream=stream):
                    fn()
                    torch.cuda.synchronize()
                    with torch.cuda.graph(graph, stream=stream):
                        for _ in range(calls):
                            fn()
                torch.cuda.synchronize()
                dist.barrier()
                for _ in range(3):
                    graph.replay()
                times = []
                for _ in range(20):
                    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                    dist.barrier()
                    torch.cuda.synchronize()
                    s.record()
                    graph.replay()
                    e.record()
                    e.synchronize()
                    times.append(s.elapsed_time(e) * 1000 / calls)
                t = torch.tensor([sorted(times)[len(times) // 2]], device=dev)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                timings.append(dict(bs=bs, path=name, us_per_layer=round(t.item(), 2)))
                del graph
            slices.threads = default_threads
        if rank == 0:
            out_q.put(dict(results=results, timings=timings))
        dist.barrier()
        dist.destroy_process_group()
    except Exception as e:  # report to the parent, which fails the test
        errors.put(f"rank {rank}: {e!r}")
        raise


def test_sliced_no_worse_than_replicated():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    errors, out_q = ctx.SimpleQueue(), ctx.SimpleQueue()
    procs = [ctx.Process(target=_worker, args=(r, port, out_q, errors)) for r in range(WORLD)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(1800)
    msgs = []
    while not errors.empty():
        msgs.append(errors.get())
    assert not msgs, msgs
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    out = out_q.get()
    for line in out["results"] + out["timings"]:
        print("RESULT", json.dumps(line))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
