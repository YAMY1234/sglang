"""Balance full-attention reads without changing the DP decode shape."""

import logging
import random
import struct
import time

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.device import async_h2d

logger = logging.getLogger(__name__)


def offer(cost):
    one = two = 0.0
    for c in cost:
        if c > one:
            one, two = c, one
        elif c > two:
            two = c
    return one, one + two


def step_cap(loads, offers, rows, fixed):
    order = sorted(range(len(loads)), key=loads.__getitem__, reverse=True)
    cap = loads[order[0]]
    best = rows / (fixed + cap)
    for k in range(1, len(order)):
        c = loads[order[k]]
        held = 0
        for i in order[:k]:
            excess = loads[i] - c
            if excess <= 0:
                continue
            one, two = offers[i]
            if excess > two:
                return cap
            held += 1 if excess <= one else 2
        rate = (rows - held) / (fixed + c)
        if rate > best:
            best, cap = rate, c
    return cap


def pick_held(cost, excess):
    if excess <= 0:
        return []
    free = sorted((c, i) for i, c in enumerate(cost) if c > 0)
    for c, i in free:
        if c >= excess:
            return [i]

    # For each cheaper row, the first sufficient partner only moves left.
    best = None
    j = len(free)
    for x, (a, i) in enumerate(free):
        while j > x + 1 and a + free[j - 1][0] >= excess:
            j -= 1
        if j <= x:
            break
        if j < len(free):
            b, y = free[j]
            pair = (a + b, min(i, y), max(i, y))
            if best is None or pair < best:
                best = pair
    if best:
        return list(best[1:])
    held = []
    for c, i in sorted(free, key=lambda row: -row[0]):
        held.append(i)
        excess -= c
        if excess <= 0:
            break
    return held


class DecodeTurns:
    def __init__(self, config, rank):
        gap, *model = config.split(",")
        self.gap = int(gap)
        self.fixed, self.row, slope = map(float, model or (13.92, 0.408, 5.46))
        self.slope = slope / 1e6
        self.rank = rank
        self.force = envs.MSPARK_TURNS_FORCE.get()
        self.force_file = envs.MSPARK_TURNS_FORCE_FILE.get()
        self.arm = None
        self.rng = random.Random(1228 + rank)
        self.previous = None
        self.stats = 0
        self._reset(time.monotonic())

    def _reset(self, now):
        self.start = now
        self.steps = self.held = 0
        self.before = self.after = self.peak = self.after_peak = self.share = 0

    def publish(self, reqs):
        cost = []
        force = self.force is not None or self.force_file
        for req in reqs:
            eligible = (
                req.turns_steps >= 2
                and req.to_finish is None
                and req.discard_output_reason is None
                and not req.is_retracted
                and req.kv.restore_done_event is None
                and req.custom_logit_processor is None
                and (
                    force
                    or req.turns_last_hold is None
                    or req.turns_steps - req.turns_last_hold >= self.gap
                )
            )
            cost.append(req.kv.kv_committed_len * self.slope if eligible else 0.0)
        self.cost = cost
        # Row count and context already travel in columns 0 and 10. Preserve
        # both offers exactly in the int64 gather, plus last step's counters.
        a, b = struct.unpack("qq", struct.pack("dd", *offer(cost)))
        return a, b, self.stats

    def _forced(self, reqs):
        if self.force_file:
            with open(self.force_file) as f:
                arm = f.read().strip()
            if self.arm != arm:
                if self.arm is not None and not self.rank:
                    logger.info(
                        "turns force=%s steps=%d held=%d",
                        self.arm,
                        self.arm_steps,
                        self.arm_held,
                    )
                self.arm = arm
                self.arm_steps = self.arm_held = 0
                self.force = None if arm == "long" else float(arm)
        if self.arm == "long":
            held = [
                i
                for i, r in enumerate(reqs)
                if self.cost[i] and r.kv.kv_committed_len >= 600000
            ]
        else:
            held = [
                i
                for i, c in enumerate(self.cost)
                if c and self.rng.random() < self.force
            ]
        if self.force_file:
            self.arm_steps += 1
            self.arm_held += len(held)
        return held

    def select(self, batch, info):
        # Consume the previous decode's counters even on an idle/prefill poll.
        if not self.rank and self.previous is not None:
            self._record(info.tp0_info_cpu[:, -2].tolist())
            self.previous = None
        self.stats = 0
        counts = info.global_num_tokens
        if not any(counts):
            return
        if not info.is_extend_in_batch:
            loads = [
                n * self.row + ctx * self.slope
                for n, ctx in zip(counts, info.global_attention_pairs)
            ]
            if not self.rank:
                self.previous = loads
        if not self.cost:
            return

        reqs = batch.reqs
        if info.is_extend_in_batch:
            held = []
        elif self.force is not None or self.force_file:
            held = self._forced(reqs)
        elif counts.count(0) >= len(counts) - 1:
            held = []
        else:
            offers = info.tp0_info_cpu[:, -4:-2].view(torch.float64).tolist()
            cap = step_cap(loads, offers, sum(counts), self.fixed)
            held = pick_held(self.cost, loads[self.rank] - cap)

        mask = [False] * len(reqs)
        share = saved = 0
        for req in reqs:
            req.turns_steps += 1
        for i in held:
            mask[i] = True
            req = reqs[i]
            req.turns_last_hold = req.turns_steps
            req.turns_holds += 1
            share = max(share, req.turns_holds / req.turns_steps)
            saved += self.cost[i]
        # Saved nanoseconds, peak lifetime share in basis points, held count.
        self.stats = (
            (round(saved * 1e6) << 24) | (round(share * 10000) << 8) | len(held)
        )
        batch.turns_held_cpu = mask
        batch.turns_held = async_h2d(mask, dtype=torch.bool, device=batch.device)

    def _record(self, stats):
        loads = self.previous
        after = [w - (s >> 24) / 1e6 for w, s in zip(loads, stats)]
        self.steps += 1
        self.held += sum(s & 255 for s in stats)
        self.share = max(self.share, max((s >> 8) & 65535 for s in stats))
        self.before += sum(loads) / len(loads)
        self.peak += max(loads)
        self.after += sum(after) / len(after)
        self.after_peak += max(after)
        now = time.monotonic()
        if now - self.start >= 60:
            n = self.steps
            logger.info(
                "turns steps=%d held/step=%.3f load_ms mean/max=%.3f/%.3f "
                "after=%.3f/%.3f max_request_share=%.4f",
                n,
                self.held / n,
                self.before / n,
                self.peak / n,
                self.after / n,
                self.after_peak / n,
                self.share / 10000,
            )
            self._reset(now)
