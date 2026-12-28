"""CPU checks for the placement algorithm. No SGLang installation required."""

import time
from pathlib import Path

import numpy as np
import pytest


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
