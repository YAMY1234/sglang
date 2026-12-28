"""Run with torchrun --nproc-per-node 4 test/manual/test_ergo_online_rebalance.py."""

import logging
import os
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

EP, LOCAL, K, H, I, ROWS = 4, 64, 8, 8192, 4096, 8192
E = EP * LOCAL


def make_layer(index, rank):
    import deep_gemm
    from sglang.srt.layers.moe.topk import biased_topk_jit_kernel_impl
    from sglang.srt.models.ergo import ErgoMoEFeedForward

    # Use the target's router and launch without constructing attention or a KV pool.
    m = object.__new__(ErgoMoEFeedForward)
    torch.nn.Module.__init__(m)
    m.first_local_expert_id = rank * LOCAL
    m.end_local_expert_id = (rank + 1) * LOCAL
    m.local_logical_expert_ids = None
    m.rms_norm_eps = 1e-5
    rng = torch.Generator(device="cuda").manual_seed(100 + index)
    m.gate_kernel = torch.empty(E, H, device="cuda", dtype=torch.bfloat16).normal_(
        std=0.01, generator=rng
    )
    m.router_bias = torch.empty(E, device="cuda").uniform_(-0.01, 0.01, generator=rng)
    m.router_bias[index * LOCAL : (index + 1) * LOCAL].add_(0.04)
    m.expert_output_norm = SimpleNamespace(
        scale=torch.empty(E, H, device="cuda").normal_(1, 0.1, generator=rng)
    )

    def route(x, logits):
        weights, ids = biased_topk_jit_kernel_impl(
            x, logits, m.router_bias, K, renormalize=True, scoring_func="sigmoid"
        )
        m.ids = ids
        return SimpleNamespace(topk_ids=ids, topk_weights=weights)

    m.topk_router = route
    rng.manual_seed(1000 + index * EP + rank)

    def matrix(n, k):
        w = torch.randint(
            -128,
            128,
            (LOCAL, n, k // 2),
            dtype=torch.int8,
            device="cuda",
            generator=rng,
        )
        exponents = torch.randint(
            6, 9, (LOCAL, n, k // 32), device="cuda", generator=rng
        )
        sf = deep_gemm.transform_sf_into_required_layout(
            torch.exp2(-exponents.float()), mn=n, k=k, recipe=(1, 32), num_groups=LOCAL
        )
        return w, sf

    l1, l2 = deep_gemm.transform_weights_for_mega_moe(
        matrix(I, H), matrix(H, I), activation="relu2", mma_type="fp8xfp4"
    )
    m.experts = SimpleNamespace(mega_l1_weights=l1, mega_l2_weights=l2)
    return m


def expert_rows(m):
    # Read the kernel arguments independently of the adapter's tensor list.
    for w, sf in (m.experts.mega_l1_weights, m.experts.mega_l2_weights):
        yield w.transpose(0, 1) if w.ndim == 4 else w
        yield sf


def router_rows(m):
    return m.gate_kernel, m.router_bias, m.expert_output_norm.scale


def checkpoint(m):
    rows = []
    for t in expert_rows(m):
        local = t.contiguous().view(LOCAL, -1).view(torch.uint8)
        original = local.new_empty(E, local.size(1))
        dist.all_gather_into_tensor(original, local)
        rows.append(original)
    return rows + [t.clone() for t in router_rows(m)]


def check_slots(m, originals, mapping):
    order = torch.tensor(mapping, device="cuda")
    local = order[m.first_local_expert_id : m.end_local_expert_id]
    for t, expected in zip(expert_rows(m), originals[:4]):
        actual = t.contiguous().view(LOCAL, -1).view(torch.uint8)
        assert torch.equal(actual, expected.index_select(0, local))
    for t, expected in zip(router_rows(m), originals[4:]):
        assert torch.equal(t.view(torch.uint8), expected[order].view(torch.uint8))


def difference(x, y):
    delta = (x.float() - y.float()).abs()
    count, peak = torch.count_nonzero(delta), delta.max()
    dist.all_reduce(count)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    return count.item(), peak.item()


@torch.no_grad()
def run(rank):
    import deep_gemm
    from deep_gemm.mega import SymmBuffer
    from sglang.srt.eplb.online_rebalance import OnlineRebalance
    from sglang.srt.layers.moe.ergo_expert_rebalance import online_layer
    from sglang.srt.layers.moe.ergo_mega_moe import _launch, _route_into_buffer

    deep_gemm.set_num_sms(150)
    group = dist.group.WORLD
    layers = [make_layer(i, rank) for i in range(2)]
    originals = [checkpoint(m) for m in layers]
    buf = SymmBuffer(
        group,
        E,
        ROWS,
        K,
        H,
        I,
        mma_type="fp8xfp4",
        activation="relu2",
        gather_output=True,
    )
    manager = OnlineRebalance(
        [online_layer(m) for m in layers],
        group,
        (3, 132, 4, 4, 4),
        K,
        dtype=torch.int32,
    )
    for i, m in enumerate(layers):
        m.online_stats = {"cumulative_local_expert_recv_stats": manager.stats.picks[i]}
    torch.manual_seed(500 + rank)
    x = torch.randn(ROWS, H, device="cuda", dtype=torch.bfloat16)

    def forward():
        y = x.new_empty(len(layers), ROWS, H)
        for m, out in zip(layers, y):
            _route_into_buffer(m, buf, x)
            _launch(m, buf, out, broadcast_y=False)
        return y

    def sample():
        start = manager.stats.picks.clone()
        counts = torch.zeros(len(layers), E, device="cuda", dtype=torch.long)
        outputs = []
        for _ in range(3):
            outputs.append(forward())
            for m, row in zip(layers, counts):
                row.add_(torch.bincount(m.ids.flatten().long(), minlength=E))
            manager.on_forward_pass_end()
        dist.all_reduce(counts)
        assert (counts.sum(1) == 3 * EP * ROWS * K).all()
        assert torch.equal(manager.stats.picks - start, counts.chunk(EP, dim=1)[rank])
        loads = counts.view(len(layers), EP, LOCAL).sum(2).float()
        ratios = loads.max(1).values / loads.mean(1)
        if rank == 0:
            print(f"round={manager.round} counters=exact max/mean={ratios.tolist()}")
        return outputs

    manager.start()
    baseline = sample()
    for rnd in (1, 2):
        old = manager.mapping.copy()
        while manager.step < manager.next + 127:
            manager.on_forward_pass_end()
        # Skip idle forwards, but let the worker finish before timing the exchange.
        manager.future.result()
        dist.barrier()
        for i in range(len(layers)):
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            manager.on_forward_pass_end()
            end.record()
            end.synchronize()
            pause = torch.tensor(start.elapsed_time(end), device="cuda")
            dist.all_reduce(pause, op=dist.ReduceOp.MAX)
            if rank == 0:
                print(f"round={rnd} pass={i + 1} pause_ms={pause.item():.3f}")
            if manager.round == rnd:
                break
        assert manager.round == rnd
        assert np.any(old != manager.mapping, axis=1).all()
        for m, saved, order in zip(layers, originals, manager.mapping):
            check_slots(m, saved, order)
        current = sample()

    manager.worker.shutdown()
    assert torch.isfinite(baseline[0]).all() and baseline[0].any()
    swapped = difference(baseline[0], current[0])
    # Atomic RMS partials have a variable order. Measure the envelope of repeat pairs.
    repeats = [difference(ys[0], y) for ys in (baseline, current) for y in ys[1:]]
    repeats.extend(difference(forward(), forward()) for _ in range(32))
    limit = tuple(map(max, zip(*repeats)))
    if rank == 0:
        print(
            f"repeat_pairs={len(repeats)} diff_count_max={limit[0]} max_abs={limit[1]}"
        )
        print(f"after_swaps diff_count={swapped[0]} max_abs={swapped[1]}")
    assert swapped[0] <= limit[0] and swapped[1] <= limit[1]
    buf.destroy()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    assert dist.get_world_size() == EP
    run(dist.get_rank())
    dist.barrier()
    if dist.get_rank() == 0:
        print("PASS")
    dist.destroy_process_group()
