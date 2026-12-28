"""CPU checks for the placement algorithm. No SGLang installation required."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist


def reference(owners, counts, ep, limit):
    """dyn.py swaps, looping over peers in logical expert order."""
    owners = owners.copy()
    used = []
    for row, weights in zip(owners, counts):
        loads = np.bincount(row, weights, minlength=ep)
        for _ in range(limit):
            a = loads.argmax()
            best = None
            left = np.flatnonzero(row == a)
            for b in range(ep):
                if a == b:
                    continue
                right = np.flatnonzero(row == b)
                delta = weights[left, None] - weights[None, right]
                value = np.maximum(loads[a] - delta, loads[b] + delta)
                i, j = np.unravel_index(value.argmin(), value.shape)
                if best is None or value[i, j] < best[0]:
                    best = value[i, j], left[i], right[j], b, delta[i, j]
            peak, e, f, b, d = best
            if peak >= loads[a] * (1 - 1e-4) or loads[a] / loads.mean() < 1.01:
                break
            row[e], row[f] = b, a
            loads[a] -= d
            loads[b] += d
            used.append((e, f))
    return owners, len(used)


@pytest.mark.parametrize("zipf", [False, True])
def test_plan(monkeypatch, zipf):
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[2] / "python/sglang/srt/eplb")
    )
    from online_rebalance import plan

    rng = np.random.default_rng(42)
    layers, ep, local = 62, 16, 16
    shape = layers, ep * local
    identity = np.tile(np.arange(shape[1]), (layers, 1))
    mapping = identity.copy()
    replay = identity.copy()
    history = np.zeros(shape)
    for limit in (16, 4):
        counts = rng.integers(1, 5000, size=shape)
        if zipf:
            counts = (counts * 100 / (1 + identity) ** 0.85).astype(int)
        counts[0] = 0
        counts[1] = 7
        counts[2] = np.where(identity[2] < local, 5, 1)
        history = 0.5 * history + counts
        expected, total = reference(mapping.argsort(1) // local, history, ep, limit)
        start = time.perf_counter()
        new, swaps = plan(history, mapping, ep, limit)
        print(f"zipf={zipf} limit={limit} seconds={time.perf_counter() - start:.4f}")
        again, repeated = plan(history, mapping, ep, limit)
        assert repeated == swaps and len(swaps) == total
        np.testing.assert_array_equal(again, new)
        np.testing.assert_array_equal(np.sort(new, axis=1), identity)
        np.testing.assert_array_equal(mapping, replay)
        for layer, x, y in swaps:
            assert x // local != y // local
            replay[layer, [x, y]] = replay[layer, [y, x]]
        np.testing.assert_array_equal(new, replay)
        np.testing.assert_array_equal(new.argsort(1) // local, expected)
        loads = np.stack(
            [np.bincount(m, w, minlength=ep) for m, w in zip(expected, history)]
        )
        actual = (
            np.take_along_axis(history, new, axis=1).reshape(layers, ep, local).sum(2)
        )
        np.testing.assert_allclose(
            actual[1:].max(1) / actual[1:].mean(1), loads[1:].max(1) / loads[1:].mean(1)
        )
        mapping = new


def _run_rank(rank, extra, stops):
    from online_rebalance import OnlineLayer, OnlineRebalance, plan

    local = slice(rank * 6, (rank + 1) * 6)
    identity = np.tile(np.arange(12), (6, 1))
    hot = np.array([2, 0, 2, 6, 4, 2])[:, None]
    counts = np.where(identity < hot, 10, 1)
    target, swaps = plan(counts, identity, 2, 4)
    assert [i for i, _, _ in swaps] == [0, 2, 3, 3, 3, 4, 4, 5]
    offsets = 100 * np.arange(len(identity))[:, None]

    routers = torch.from_numpy(identity + offsets)
    layers = []
    for router in routers:

        def permute(order, row=router):
            row.copy_(row[order])

        layers.append(OnlineLayer([router[local].clone()], permute))

    manager = OnlineRebalance(layers, rank, (1, 134, 4, 1, *extra), 1, True)
    manager.start()
    current = identity.copy()
    logical = np.zeros_like(identity)
    with patch.object(manager.exchange, "apply", wraps=manager.exchange.apply) as apply:
        for step in range(1, 136):
            physical = counts if step == 1 else identity + step
            manager.stats.picks.add_(torch.from_numpy(physical[:, local]))
            manager.stats.ties.add_(1)
            if step > 1:
                for row, order, picks in zip(logical, current, physical):
                    row[order] += picks
            manager.on_forward_pass_end()
            if 129 <= step < 129 + len(stops):
                stop = stops[step - 129]
                current[:stop] = target[:stop]
                np.testing.assert_array_equal(manager.mapping, current)
                np.testing.assert_array_equal(routers.numpy(), current + offsets)
                weights = torch.stack([layer.tensors[0] for layer in layers])
                assert torch.equal(weights, routers[:, local])
                assert manager.round == int(stop == len(target))
            assert apply.call_count == min(len(stops), max(0, step - 128))
        batches = [call.args[2] for call in apply.call_args_list]
    manager.worker.shutdown()
    actual, _, ties = manager.stats.read(manager.previous, manager.mapping)
    np.testing.assert_array_equal(actual, logical)
    assert ties == 134 * len(identity) * 2
    assert [swap for batch in batches for swap in batch] == swaps
    return manager.mapping, weights, batches


def test_spread(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[2] / "python/sglang/srt/eplb")
    )
    from online_rebalance import OnlineRebalance, logger

    with pytest.raises(ValueError, match="period >= 134"):
        OnlineRebalance([None] * 6, None, (1, 133, 4, 1, 2), 1)

    # Two CPU ranks exchange packed bytes and counter windows in memory.
    inbox = [Queue(), Queue()]

    def peer_data(rank, data):
        inbox[1 - rank].put(data.clone())
        return inbox[rank].get(timeout=5)

    def exchange(output, data, recv_sizes, send_sizes, group):
        sent = data.split(send_sizes)
        chunks = output.split(recv_sizes)
        chunks[group].copy_(sent[group])
        chunks[1 - group].copy_(peer_data(group, sent[1 - group]))

    def gather(output, data, group):
        rows = output.view(2, -1)
        rows[group].copy_(data)
        rows[1 - group].copy_(peer_data(group, data))

    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "get_rank", lambda group: group)
    monkeypatch.setattr(dist, "all_to_all_single", exchange)
    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(torch, "empty_like", lambda t, **kw: t.new_empty(t.shape))

    def run(extra, stops):
        n = len(stops)
        with (
            patch("torch.cuda.Event") as event,
            patch.object(logger, "info") as log,
            ThreadPoolExecutor(2) as pool,
        ):
            event.return_value.elapsed_time.side_effect = range(1, n + 1)
            results = list(pool.map(lambda r: _run_rank(r, extra, stops), range(2)))
            log.assert_called_once()
            fmt, *args = log.call_args.args
            line = fmt % tuple(args)
            assert f"forward={128 + n} " in line
            assert f"apply_gpu_ms={sum(range(1, n + 1)):.3f} " in line
            assert f"passes={n} pause_ms_max={n:.3f}" in line
            return results

    baseline = run((), [6])
    for pairs, stops in [(0, [6]), (2, [3, 4, 5, 6])]:
        results = run((pairs,), stops)
        for (one, weights, calls), (mapping, actual, batches) in zip(baseline, results):
            np.testing.assert_array_equal(mapping, one)
            assert torch.equal(actual, weights)
            if pairs:
                assert [len(batch) for batch in batches] == [2, 3, 2, 1]
            else:
                assert batches == calls


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
