"""Online placement for equal-size EP shards without replicas."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def exchange_group(group):
    """The same ranks with few NCCL channels. The first all-to-all of a 16-GPU
    group keeps 5.9 GiB per GPU at NCCL's defaults and 0.7 GiB at 4 CTAs."""
    options = dist.ProcessGroupNCCL.Options()
    options.config.min_ctas, options.config.max_ctas = 1, 4
    return dist.new_group(dist.get_process_group_ranks(group), pg_options=options)


class PickStatistics:
    """Cumulative device counters. A window can span one placement change."""

    def __init__(self, layers, local, group, device, check_ties=False):
        self.group = group
        self.local = local
        self.counters = torch.zeros(
            layers * (local + check_ties), dtype=torch.int64, device=device
        )
        self.picks = self.counters[: layers * local].view(layers, local)
        self.ties = self.counters[layers * local :] if check_ties else None
        self.base = torch.empty_like(self.counters)
        self.window = self.counters.new_zeros((2, self.counters.numel()))
        self.gathered = self.window.new_empty(
            (dist.get_world_size(group), *self.window.shape)
        )
        self.host = torch.empty_like(self.gathered, device="cpu", pin_memory=True)
        self.ready = torch.cuda.Event()

    def snapshot(self):
        self.base.copy_(self.counters)

    def split(self, first=0, stop=None):
        # Only these layers switch maps now. Layer-wide tie totals can split
        # with the last slice, which includes the tail of the counter buffer.
        end = None if stop is None or stop == len(self.picks) else stop * self.local
        rows = slice(first * self.local, end)
        torch.sub(self.counters[rows], self.base[rows], out=self.window[0, rows])
        self.base[rows].copy_(self.counters[rows])

    def gather(self):
        torch.sub(self.counters, self.base, out=self.window[1])
        self.snapshot()
        dist.all_gather_into_tensor(
            self.gathered.flatten(), self.window.flatten(), group=self.group
        )
        self.host.copy_(self.gathered, non_blocking=True)
        self.ready.record()

    def read(self, previous, current):
        self.ready.synchronize()
        data = self.host.numpy()
        n = self.picks.numel()
        parts = data[:, :, :n].reshape(len(data), 2, len(current), self.local)
        slots = parts.transpose(1, 2, 0, 3).reshape(2, *current.shape)
        logical = sum(
            np.take_along_axis(x, m.argsort(1), axis=1)
            for x, m in zip(slots, (previous, current))
        )
        ties = int(data[:, :, n:].sum()) if self.ties is not None else None
        return logical, slots, ties


def plan(counts: np.ndarray, mapping: np.ndarray, ep_size: int, max_swaps: int):
    """Logical picks and physical-to-logical map -> new map and ordered slot swaps."""
    result = mapping.copy()
    swaps = []
    local = mapping.shape[1] // ep_size
    for layer, (order, weights) in enumerate(
        zip(result, counts.astype(float, copy=False))
    ):
        positions = order.argsort()
        loads = np.bincount(positions // local, weights, minlength=ep_size)
        for _ in range(max_swaps):
            a = int(loads.argmax())
            if loads[a] <= 0 or loads[a] / loads.mean() < 1.01:
                break
            # Lexicographic ties by peer, then logical ids, even after earlier swaps.
            ids = np.sort(order.reshape(ep_size, local), axis=1)
            delta = weights[ids[a]][None, :, None] - weights[ids][:, None, :]
            peaks = np.maximum(loads[a] - delta, loads[:, None, None] + delta)
            b, i, j = np.unravel_index(peaks.argmin(), peaks.shape)
            if peaks[b, i, j] >= loads[a] * (1 - 1e-4):
                break
            e, f = ids[a, i], ids[b, j]
            x, y = int(positions[e]), int(positions[f])
            swaps.append((layer, x, y))
            order[x], order[y] = f, e
            positions[e], positions[f] = y, x
            loads[a] -= delta[b, i, j]
            loads[b] += delta[b, i, j]
    return result, swaps


@dataclass
class OnlineLayer:
    tensors: list[torch.Tensor]
    permute_router: Callable[[torch.Tensor], None]


class ExpertExchange:
    """Pack disjoint swaps by peer, splitting even a single tensor if necessary."""

    def __init__(self, layers, group, capacity=128_000_000):
        self.layers = layers
        self.group = group
        self.ep = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        first = layers[0].tensors[0]
        self.local = len(first)
        self.rows = [
            [t.view(self.local, -1).view(torch.uint8) for t in layer.tensors]
            for layer in layers
        ]
        self.send, self.recv = torch.empty(
            (2, capacity // 2), device=first.device, dtype=torch.uint8
        )
        # No expert payload. Zero-length splits can skip NCCL connection setup.
        self._exchange([1] * self.ep)

    def _exchange(self, sizes):
        size = sum(sizes)
        dist.all_to_all_single(
            self.recv[:size], self.send[:size], sizes, sizes, group=self.group
        )

    def _rounds(self, swaps):
        used = np.zeros(self.ep, dtype=np.int64)
        chunks = []
        touched = set()
        for layer, x, y in swaps:
            a, b = x // self.local, y // self.local
            # A repeated slot must read back the preceding swap's result first.
            if (layer, x) in touched or (layer, y) in touched:
                yield chunks, used
                chunks, used, touched = [], np.zeros_like(used), set()
            for t in self.rows[layer]:
                start = 0
                while start < t.size(1):
                    space = len(self.send) - max(used[a], used[b])
                    if not space:
                        yield chunks, used
                        chunks, used, touched = [], np.zeros_like(used), set()
                        continue
                    size = min(int(space), t.size(1) - start)
                    if self.rank == a or self.rank == b:
                        slot, peer = (x, b) if self.rank == a else (y, a)
                        chunks.append(
                            (peer, t[slot % self.local, start : start + size])
                        )
                    used[a] += size
                    used[b] += size
                    start += size
                    touched.update(((layer, x), (layer, y)))
        if touched:
            yield chunks, used

    @torch.no_grad()
    def apply(self, old, new, swaps, first=0):
        received = np.zeros(self.ep, dtype=np.int64)
        for chunks, used in self._rounds(swaps):
            received += used
            chunks.sort(key=lambda pair: pair[0])
            sizes = [0] * self.ep
            offset = 0
            for peer, row in chunks:
                sizes[peer] += len(row)
                self.send[offset : offset + len(row)].copy_(row)
                offset += len(row)
            self._exchange(sizes)
            offset = 0
            for _, row in chunks:
                row.copy_(self.recv[offset : offset + len(row)])
                offset += len(row)

        perm = np.take_along_axis(old.argsort(1), new, axis=1)
        indices = torch.from_numpy(perm).to(self.send.device, non_blocking=True)
        for i in np.flatnonzero((old != new).any(1)):
            self.layers[first + i].permute_router(indices[i])
        return received


def _passes(per_layer, pairs):
    first = offset = used = 0
    for i, count in enumerate(per_layer):
        if pairs and used and count and used + count > pairs:
            yield first, i, slice(offset, offset + used)
            first, offset, used = i, offset + used, 0
        used += count
    yield first, len(per_layer), slice(offset, offset + used)


def _imbalance(slots, ep):
    loads = slots.reshape(len(slots), ep, -1).sum(2)
    means = loads.mean(1)
    return np.divide(
        loads.max(1), means, out=np.ones_like(means), where=means > 0
    ).mean()


def _now():
    return datetime.now(ZoneInfo("America/Los_Angeles")).strftime(
        "%Y-%m-%d %H:%M:%S.%f PT"
    )


class OnlineRebalance:
    """Only the target forward stream advances the clock and installs plans."""

    def __init__(self, layers, group, schedule, top_k, check_ties=False):
        if len(schedule) == 4:
            schedule = (*schedule, 0)
        self.next, self.period, self.limit, self.later, self.pairs = schedule
        if self.pairs and self.period < 128 + len(layers):
            raise ValueError(
                f"Require period >= {128 + len(layers)}: worst case is "
                f"{len(layers)} layers at one layer per pass starting at offset 128"
            )
        if self.next < 1 or self.period <= 128 or min(self.limit, self.later) < 0:
            raise ValueError(
                "Require first >= 1, period > 128 and nonnegative swap limits"
            )
        self.exchange = ExpertExchange(layers, group)
        self.ep = self.exchange.ep
        self.top_k = top_k
        local = self.exchange.local
        self.stats = PickStatistics(
            len(layers), local, group, self.exchange.send.device, check_ties
        )
        self.previous = self.mapping = np.tile(
            np.arange(self.ep * local), (len(layers), 1)
        )
        self.history = np.zeros_like(self.mapping, dtype=float)
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="online-eplb"
        )
        self.started = False
        self.step = self.round = self.last = 0

    def start(self):
        if not self.started:
            self.stats.snapshot()
            self.started = True

    def _plan(self):
        counts, slots, ties = self.stats.read(self.previous, self.mapping)
        self.history *= 0.5
        self.history += counts
        new, swaps = plan(self.history, self.mapping, self.ep, self.limit)
        before, after = (
            _imbalance(np.take_along_axis(self.history, m, axis=1), self.ep)
            for m in (self.mapping, new)
        )
        rows = int(counts.sum()) // (len(counts) * self.top_k)
        metrics = (
            f"rows={rows} measured_max/mean={_imbalance(slots.sum(0), self.ep):.5f} "
            f"before={before:.5f} predicted_after={after:.5f}"
        )
        if self.round:
            metrics += f" previous_round_after={_imbalance(slots[1], self.ep):.5f}"
        if ties is not None:
            metrics += f" tied_rows={ties}"
        return new, swaps, metrics

    def on_forward_pass_end(self):
        # Armed by the first request: some front ends send no end-of-warmup message.
        self.start()
        self.step += 1
        offset = self.step - self.next
        if self.step == 1 or offset == 1:
            self.window_start = _now()
        if offset == 0:
            self.start_time = self.window_start
            self.end_time = _now()
            self.stats.gather()
        elif offset == 8:
            self.future = self.worker.submit(self._plan)
        elif offset >= 128:
            if offset == 128:
                self.applying = self._apply()
            next(self.applying, None)

    def _apply(self):
        new, swaps, metrics = self.future.result()
        per_layer = np.bincount([s[0] for s in swaps], minlength=len(new))
        self.previous = self.mapping
        self.mapping = self.previous.copy()
        received = np.zeros(self.ep, dtype=np.int64)
        host_ms = 0.0
        timings = []
        for first, stop, batch in _passes(per_layer, self.pairs):
            if first:
                yield
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            t = time.perf_counter()
            start.record()
            self.stats.split(first, stop)
            received += self.exchange.apply(
                self.previous[first:stop], new[first:stop], swaps[batch], first
            )
            self.mapping[first:stop] = new[first:stop]
            end.record()
            host_ms += (time.perf_counter() - t) * 1000
            timings.append((start, end))
        self.round += 1
        if self.exchange.rank == 0:
            audit = (
                f"online_eplb wall={_now()} round={self.round} start_order=checkpoint "
                f"window={self.last + 1}@{self.start_time}..{self.next}@{self.end_time} "
                f"forward={self.step} {metrics} swaps={len(swaps)} "
                f"swaps_per_layer_min/mean/max={per_layer.min()}/{per_layer.mean():.2f}/{per_layer.max()} "
                f"recv_MB_mean/max={received.mean() / 1e6:.3f}/{received.max() / 1e6:.3f} "
                f"apply_host_ms={host_ms:.3f}"
            )
            self.worker.submit(self._log, audit, timings)
        self.last, self.next = self.next, self.next + self.period
        self.limit = self.later

    @staticmethod
    def _log(audit, timings):
        timings[-1][1].synchronize()
        pauses = [start.elapsed_time(end) for start, end in timings]
        logger.info(
            "%s apply_gpu_ms=%.3f passes=%d pause_ms_max=%.3f",
            audit,
            sum(pauses),
            len(pauses),
            max(pauses),
        )
