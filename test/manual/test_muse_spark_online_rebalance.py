"""EP4 SM10x integration test. Run with run-eplb.sh (k10 FlashInfer overlay)."""

import logging
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

EP, LOCAL, K, H, ROWS = 4, 16, 8, 4096, 208
E = EP * LOCAL


def dispatcher():
    from flashinfer.moe_ep import (
        BootstrapConfig,
        MoEEpCommParams,
        NVLinkOneSidedConfig,
        create_communication,
    )
    from sglang.srt.layers.moe.token_dispatcher import flashinfer as fi

    group = dist.group.WORLD
    d = object.__new__(fi.FlashinferDispatcher)
    d.ep_rank, d.ep_size = group.rank(), group.size()
    d.max_num_tokens = 1024
    d.runner_backend = d.sp_prefill_moe_a2a = d.decode_a2a_namespace = None
    d.dispatch_type = fi.FlashinferA2ADispatchType.BF16
    d.payload_in_workspace = False
    d.moe_a2a = create_communication(
        BootstrapConfig(world_size=EP, rank=d.ep_rank, process_group=group),
        MoEEpCommParams(
            num_experts=E,
            top_k=K,
            max_tokens_per_rank=d.max_num_tokens,
            hidden_size=H,
            dtype=torch.bfloat16,
            invalid_expert_id=-1,
        ),
        backend=NVLinkOneSidedConfig(
            comm_backend=fi.TorchDistributedCommBackend(group), sync_protocol="fence"
        ),
    )
    return d


def checkpoint(param, rng):
    shape = (E, *param.shape[1:])
    t = torch.empty(shape, dtype=param.dtype, device="cuda")
    if t.dtype == torch.uint8:
        return t.random_(0, 256, generator=rng)
    if t.dtype == torch.float8_e4m3fn:
        return (
            torch.empty(shape, device="cuda").uniform_(1, 4, generator=rng).to(t.dtype)
        )
    if t.dtype == torch.bfloat16:
        return t.normal_(std=0.02, generator=rng)
    return t.uniform_(0.002, 0.003, generator=rng)


def load_model(d, placement):
    """Use the static stack loader and post-load hook without attention or a KV pool."""
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.models import muse_spark as ms

    model = object.__new__(ms.MuseSparkTextForCausalLM)
    torch.nn.Module.__init__(model)
    model.nvfp4_checkpoint, model.int4_checkpoint = True, False
    model.config = SimpleNamespace(
        num_shared_experts=0,
        num_local_experts=E,
        num_experts_per_tok=K,
        routed_scaling_factor=1.0,
        output_multiplier=1.0,
        hidden_size=H,
        moe_hidden_size=H,
        moe_intermediate_size=1024,
        rms_norm_eps=1e-6,
        post_norm_eps=1e-8,
    )
    quant = ModelOptFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        group_size=16,
        use_per_token_activation=True,
    )
    layers = []
    model.model = SimpleNamespace(
        language_model=SimpleNamespace(
            layers=layers, embed_tokens=None, _dp_moe_dispatcher=d
        )
    )
    model.moes = torch.nn.ModuleList()
    rng = torch.Generator(device="cuda").manual_seed(901)
    with patch.object(ms, "_ep_placement", return_value=placement):
        for i, fp4 in enumerate((True, True, False)):
            with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
                m = ms.MuseSpark1xMoE(model.config, i, fp4, "", quant if fp4 else None)
            model.moes.append(m)
            layers.append(
                SimpleNamespace(
                    is_moe_layer=True,
                    mlp=m,
                    post_attention_residual_gate=None,
                    post_feedforward_residual_gate=None,
                )
            )
            m.set_dp_dispatcher(d, False)
            m.gate.weight.normal_(std=0.015, generator=rng)
            bias = m.gate.e_score_correction_bias.uniform_(-0.03, 0.03, generator=rng)
            bias[:LOCAL].add_(0.24)  # Hot first rank in checkpoint order.
            m.pre_expert_norm.weight.zero_()
            experts = m.experts
            experts.post_expert_norm.weight.normal_(std=0.1, generator=rng)
            for name, param in experts.named_parameters(recurse=False):
                stack = checkpoint(param, rng)
                if param.dtype == torch.float8_e4m3fn:
                    param, stack = param.view(torch.uint8), stack.view(torch.uint8)
                model._copy_expert_stack(
                    param,
                    stack,
                    f"model.layers.{i}.mlp.experts.{name}",
                )
            if fp4:
                experts.quant_method.process_weights_after_loading(experts)
        model.post_load_weights()
    for m in model.moes:
        if m.nvfp4_checkpoint:
            m.experts.set_post_expert_norm(m.experts.post_expert_norm)
        m.gate._build_split2()
    return model


def tensors(model):
    for m in model.moes:
        yield from m.experts.parameters(recurse=False)
        yield m.gate.weight
        yield m.gate.e_score_correction_bias
        yield m.gate._split2_hi
        yield m.gate._split2_lo


def same(actual, expected):
    assert len(actual) == len(expected)
    for i, (a, b) in enumerate(zip(actual, expected)):
        assert torch.equal(
            a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
        ), i


def original_rows(model):
    # Independent of the static loader and the adapter's list of tensors.
    for i, m in enumerate(model.moes):
        for t in m.experts.parameters(recurse=False):
            if t.ndim and len(t) == LOCAL:
                row = t.view(LOCAL, -1).view(torch.uint8)
                original = row.new_empty((E, row.shape[1]))
                dist.all_gather_into_tensor(original, row)
                yield i, row, original


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = fn()
    return graph, outputs


def route_time(graph, enabled):
    # CUDA kernel time, including peer waits, excluding the rest of the MoE.
    graph.replay()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        dist.barrier()
        for _ in range(10):
            graph.replay()
        torch.cuda.synchronize()
    times = [
        e.device_time_total
        for e in prof.events()
        if "muse_spark_a2a_route_kernel" in e.name
    ]
    assert len(times) == 20, len(times)
    print(f"rank={dist.get_rank()} picks={enabled} route_us={np.median(times):.3f}")


def muse_spark(d):
    from flashinfer.autotuner import autotune
    from sglang.srt.eplb.online_rebalance import plan

    rank = d.ep_rank
    x = torch.randn(ROWS, H, device="cuda", dtype=torch.bfloat16)
    valid = ROWS - rank
    batch = SimpleNamespace(
        num_token_non_padded=torch.tensor(valid, device="cuda", dtype=torch.int32)
    )
    model = load_model(d, {})

    def forward(instance=model):
        return [m._forward_dp_a2a(x, None, batch) for m in instance.moes]

    with autotune(True):
        forward()
    baseline, _ = capture(forward)
    route_time(baseline, False)
    manager = model.init_online_rebalance()
    graph, outputs = capture(forward)
    route_time(graph, True)
    pointers = [t.data_ptr() for t in tensors(model)]
    # Save the actual sanitized receive IDs before the next layer reuses the workspace.
    received = {}

    def record(i, own, ids, lo, hi, last):
        received[i] = ids.clone()

    def with_counts(instance):
        for m in instance.moes:
            m.dp_stats = SimpleNamespace(record=record)
        result = forward(instance)
        counts = []
        for i, m in enumerate(instance.moes):
            m.dp_stats = None
            ids = received[i]
            hist = torch.bincount(ids[ids >= 0].long(), minlength=E)
            counts.append(hist[rank * LOCAL : (rank + 1) * LOCAL])
        return result, torch.stack(counts)

    reference, counts = with_counts(model)
    gathered = [torch.empty_like(counts) for _ in range(EP)]
    dist.all_gather(gathered, counts)
    logical = torch.cat(gathered, 1).cpu().numpy()
    assert (logical.sum(1) == K * sum(ROWS - r for r in range(EP))).all()
    identity = np.tile(np.arange(E), (len(model.moes), 1))
    expected, _ = plan(logical, identity, EP, 8)
    assert (expected != identity).any(axis=1).all()
    originals = list(original_rows(model))

    manager.start()
    start = manager.stats.picks.clone()
    for n in range(1, 130):
        graph.replay()
        if n == 1:
            same(outputs, reference)
            assert torch.equal(manager.stats.picks - start, counts)
        if n == 129:
            np.testing.assert_array_equal(manager.mapping, identity)
            begin, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            begin.record()
        manager.on_forward_pass_end()
    end.record()
    end.synchronize()
    print(f"rank={rank} apply_ms={begin.elapsed_time(end):.3f}")
    np.testing.assert_array_equal(manager.mapping, expected)
    assert [t.data_ptr() for t in tensors(model)] == pointers
    order = torch.tensor(expected[:, rank * LOCAL : (rank + 1) * LOCAL], device="cuda")
    for i, row, original in originals:
        assert torch.equal(row, original[order[i]])
    static = load_model(
        d, {i: torch.tensor(row, device="cuda") for i, row in enumerate(expected)}
    )
    same(list(tensors(model)), list(tensors(static)))
    before = manager.stats.picks.clone()
    graph.replay()
    reference, counts = with_counts(static)
    same(outputs, reference)
    assert torch.equal(manager.stats.picks - before, counts)
    assert all(torch.isfinite(y).all() and y.any() for y in outputs)

    # One whole layer per pass. The next gather follows the third move.
    spread = load_model(d, {})
    with patch.dict(os.environ, MSPARK_EPLB="1,131,8,2,1"):
        manager = spread.init_online_rebalance()
    graph, outputs = capture(lambda: forward(spread))
    manager.start()
    for _ in range(129):
        graph.replay()
        manager.on_forward_pass_end()

    current = identity.copy()
    total = 128 * logical
    for i, row in enumerate(expected):
        current[i] = row
        np.testing.assert_array_equal(manager.mapping, current)
        static = load_model(
            d, {j: torch.tensor(r, device="cuda") for j, r in enumerate(current)}
        )
        same(list(tensors(spread)), list(tensors(static)))
        graph.replay()
        reference, counts = with_counts(static)
        same(outputs, reference)
        dist.all_gather(gathered, counts)
        slots = torch.cat(gathered, 1).cpu().numpy()
        total += np.take_along_axis(slots, current.argsort(1), axis=1)
        manager.on_forward_pass_end()
    actual, slots, _ = manager.stats.read(manager.previous, manager.mapping)
    pre_steps = 128 + np.arange(len(expected))[:, None]
    np.testing.assert_array_equal(slots[0], pre_steps * logical)
    np.testing.assert_array_equal(actual, total)

    # Equal scores on every row. Padded rows must be excluded from the diagnostic.
    with patch.dict(os.environ, MSPARK_EPLB_CHECK_TIES="1"):
        check = static.init_online_rebalance()
    for m in static.moes:
        m.gate.weight.zero_()
        m.gate.e_score_correction_bias.zero_()
    tied, _ = capture(lambda: forward(static))
    before = check.stats.ties.clone()
    tied.replay()
    assert (check.stats.ties - before == valid).all()
    op = static.moes[0]._routing_op()
    ids = op(None, torch.zeros((1, E), device="cuda"), K, True)[1]
    assert ids.tolist() == [list(range(K))]


def second_shape():
    from sglang.srt.eplb.online_rebalance import (
        OnlineLayer,
        OnlineRebalance,
        exchange_group,
        plan,
    )

    rank = dist.get_rank()
    local = slice(8 * rank, 8 * (rank + 1))
    original, layers, routers = [], [], []
    for i in range(3):
        values = torch.arange(32, device="cuda") + i * 100
        pair = (values.to(torch.int16), values.float()[:, None, None].expand(-1, 3, 5))
        original.append(pair)
        routers.append(values.clone())

        def permute(order, router=routers[-1]):
            router.copy_(router.index_select(0, order))

        layers.append(
            OnlineLayer([t[local].clone().contiguous() for t in pair], permute)
        )
    group = exchange_group(dist.group.WORLD)
    manager = OnlineRebalance(layers, group, (1, 160, 6, 2), 1)
    identity = np.tile(np.arange(32), (3, 1))
    hot = np.arange(3)[:, None]
    before = np.where(identity // 8 == hot, 10, 1)
    first, _ = plan(before, identity, EP, 6)
    # Window two includes 128 steps before apply and 32 under the new map.
    after = np.where(first.argsort(1) // 8 == hot + 1, 10, 1)
    second, _ = plan(128.5 * before + 32 * after, first, EP, 2)
    assert (first != second).any()
    manager.start()
    for n in range(289):
        for i, row in enumerate(manager.stats.picks):
            ids = torch.arange(8, device="cuda").repeat(
                10 if rank == i + int(n >= 129) else 1
            )
            row.index_add_(0, ids, torch.ones_like(ids))
        manager.on_forward_pass_end()
        if n in (128, 288):
            np.testing.assert_array_equal(
                manager.mapping, first if n == 128 else second
            )
            for i, layer in enumerate(layers):
                order = torch.tensor(manager.mapping[i], device="cuda")
                assert torch.equal(routers[i], order + i * 100)
                same(layer.tensors, [t[order[local]] for t in original[i]])
    assert (manager.mapping != np.arange(32)).any(axis=1).all()


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    logging.basicConfig(level=logging.INFO)
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
    )
    assert dist.get_world_size() == EP
    torch.set_grad_enabled(False)
    torch.manual_seed(999 + dist.get_rank())

    from sglang.srt import runtime_context
    from sglang.srt.layers import dp_attention

    parallel = SimpleNamespace(
        tp_size=EP,
        moe_tp_size=1,
        moe_ep_size=EP,
        moe_ep_rank=dist.get_rank(),
        attn_tp_size=1,
        tp_group=SimpleNamespace(world_size=EP, device_group=dist.group.WORLD),
    )
    with (
        patch.object(runtime_context, "_PARALLEL", parallel),
        patch.object(
            dp_attention._DpGatheredBufferWrapper,
            "_global_num_tokens",
            [ROWS] * EP,
            create=True,
        ),
    ):
        muse_spark(dispatcher())
        second_shape()
    dist.barrier()
    dist.destroy_process_group()
    print("PASS")


if __name__ == "__main__":
    os.environ.update(
        MSPARK_EPLB="1,6000,8,2",
        MSPARK_ROUTE_FUSED="1",
        MSPARK_A2A_SCALEBITS="1",
        MSPARK_A2A_PUSH="1",
        SGLANG_MUSE_DEP_A2A_PTFP4="1",
    )
    main()
