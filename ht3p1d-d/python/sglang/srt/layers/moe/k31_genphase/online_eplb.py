"""K3.1 GenPhase target decode, equal-size shards in checkpoint order."""

import os
import time
from copy import copy
from dataclasses import replace
from functools import wraps

import numpy as np
import torch
import torch.distributed as dist
from sglang.srt.eplb.online_rebalance import OnlineLayer, OnlineRebalance, _imbalance, logger


class K31Layer(OnlineLayer):
    """router_rows() lists every live copy of the gate rows and biases, l2p maps logical to physical ids."""


def check_config(moe):
    from sglang.srt.environ import envs

    if (
        not envs.SGLANG_K31_RUBIN_GENPHASE_MOE.get()
        or moe.init_expert_location != "trivial"
        or moe.enable_eplb
        or moe.ep_num_redundant_experts
        or moe.elastic_ep_backend is not None
        or envs.SGLANG_K3_ROUTER_PHYSICAL_ORDER.get()
        or envs.SGLANG_K31_WEXP_ECOUNT.get()
        or os.environ.get("SGLANG_K31_WEXP_RRP", "0").strip() not in ("", "0")
    ):
        raise ValueError(
            "SGLANG_K31_ONLINE_EPLB requires GenPhase, trivial placement and fixed EP "
            "without redundant experts, static maps, ECOUNT, replay or --enable-eplb"
        )


def online_layer(moe, weights) -> OnlineLayer:
    # Both FP4 code tensors are K-major views. Never allocate replacement storage.
    tensors = []
    for codes, scales in (weights.fc1, weights.fc2):
        tensors.extend((codes.transpose(1, 2), scales))
    if weights.quant_kind != "mxfp4" or not all(t.is_contiguous() for t in tensors):
        raise ValueError("K3.1 online EPLB needs expert-major MXFP4 storage")

    gate = moe.gate
    cfg = moe.topk.topk_config
    l2p = moe._k3_id_map

    def router_rows():
        # Projections are prepared lazily, sometimes after this callback was built.
        rows = [gate.weight, gate.e_score_correction_bias, cfg.correction_bias]
        front = moe._front_w
        if front is not None:
            rows.append(front)
            split = getattr(front, "_k31_front_splitk", None)
            graph = getattr(front, "_k31_front_graph", None)
            if split is not None:
                rows.append(split.weight)
            if graph is not None:
                rows.append(graph.router.weight)
                if graph.router_part is not None:
                    rows.append(graph.router_part.weight)

        # Merged gate, matrix views and TMA maps normally alias the same rows.
        return [t[: len(l2p)] for t in {t.data_ptr(): t for t in rows}.values()]

    def permute_router(order):
        for router in router_rows():
            router.copy_(router.index_select(0, order))
        # order[new_slot] = old_slot. Keep logical ties and the combine order.
        l2p.copy_(order.argsort().index_select(0, l2p))

    layer = K31Layer(tensors, permute_router)
    layer.router_rows, layer.l2p = router_rows, l2p
    return layer


def _unfused_topk(moe):
    from sglang.srt.layers.moe.topk import select_experts

    def forward(hidden_states, router_logits):
        # The overlap and fallback paths call _to_physical after TopK.
        order = moe._k3_id_map
        cfg = moe.topk.topk_config
        return select_experts(
            hidden_states,
            router_logits.index_select(1, order),
            replace(cfg, correction_bias=cfg.correction_bias.index_select(0, order)),
            layer_id=moe.layer_idx,
        )

    return forward


class K31Rebalance(OnlineRebalance):
    """Spread a plan over forward boundaries with one shared exchange buffer."""

    def __init__(self, layers, group, schedule, top_k, layer_ids, chunk):
        if chunk < 1 or schedule[1] < 128 + (len(layers) + chunk - 1) // chunk:
            raise ValueError(
                "Need positive LAYERS and PERIOD >= 128 + ceil(layers / LAYERS)"
            )
        super().__init__(layers, group, schedule, top_k)
        self.layer_ids = layer_ids
        self.chunk = chunk
        self.pending = None

    def on_forward_pass_end(self):
        super().on_forward_pass_end()
        if self.pending is not None:
            self._apply_chunk()

    def _apply(self):
        new, swaps, _ = self.future.result()
        by_layer = [[] for _ in self.layer_ids]
        for i, a, b in swaps:
            by_layer[i].append((0, a, b))
        self.previous = self.mapping.copy()
        self.pending = (0, new, by_layer)

    def _digest(self, i):
        """Byte sums of this rank's experts and router copies in layer i."""
        ex = self.exchange
        # A sum of int32 widens its whole input first: 1.2 GB for one weight table.
        experts = torch.stack(
            [
                torch.cat([part.sum(1) for part in row.view(torch.int32).split(4)])
                for row in ex.rows[i]
            ],
            1,
        )
        router = torch.stack(
            [
                t.reshape(len(t), -1).contiguous().view(torch.int32).sum(1)
                for t in ex.layers[i].router_rows()
            ]
        )
        return experts, router

    def _verify(self, i, before, perm, new):
        """Every slot must hold the bytes of the expert the plan puts there, the same router on all ranks.
        Returns the pinned counts (experts, router rows, map entries wrong), summed over ranks."""
        ex = self.exchange
        group, l2p = ex.group, ex.layers[i].l2p
        table = before[0].new_empty((ex.ep * ex.local, before[0].size(1)))
        dist.all_gather_into_tensor(table, before[0], group=group)
        perm = torch.from_numpy(perm).to(l2p.device, non_blocking=True)
        experts, router = self._digest(i)
        top = router.clone()
        dist.all_reduce(top, op=dist.ReduceOp.MAX, group=group)
        want = torch.from_numpy(new.argsort()).to(l2p.device, non_blocking=True)
        bad = torch.stack(
            [
                (experts != table[perm].chunk(ex.ep)[ex.rank]).any(1).sum(),
                ((router != before[1][:, perm]) | (router != top)).sum(),
                (l2p != want).sum(),
            ]
        )
        dist.all_reduce(bad, group=group)
        return bad.to("cpu", non_blocking=True)

    @staticmethod
    def _log_checked(audit, start, end, bad):
        end.synchronize()
        experts, router, ids = bad.tolist()
        logger.log(
            40 if experts or router or ids else 20,
            "%s apply_gpu_ms=%.3f experts_wrong=%d router_rows_wrong=%d map_wrong=%d",
            audit,
            start.elapsed_time(end),
            experts,
            router,
            ids,
        )

    def _apply_chunk(self):
        first, new, swaps = self.pending
        stop = min(first + self.chunk, len(new))
        # Split the measurement window exactly where these slots change owners.
        stats = self.stats
        region = slice(first * stats.local, stop * stats.local)
        current, base = stats.counters[region], stats.base[region]
        torch.sub(current, base, out=stats.window[0, region])
        base.copy_(current)
        exchange = copy(self.exchange)
        for i in range(first, stop):
            if not swaps[i]:
                continue
            exchange.layers = self.exchange.layers[i : i + 1]
            exchange.rows = self.exchange.rows[i : i + 1]
            old = self.mapping[i : i + 1]
            target = new[i : i + 1]
            if exchange.rank == 0:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                t = time.perf_counter()
            perm = np.take_along_axis(old.argsort(1), target, axis=1)[0]
            before = self._digest(i)
            exchange.apply(old, target, swaps[i])
            bad = self._verify(i, before, perm, target[0])
            if exchange.rank == 0:
                end.record()
                host_ms = (time.perf_counter() - t) * 1000
                before, after = (
                    _imbalance(self.history[i][m], self.ep) for m in (old, target)
                )
                self.worker.submit(
                    self._log_checked,
                    f"k31_online_eplb step={self.step} layer={self.layer_ids[i]} "
                    f"pairs={len(swaps[i])} apply_host_ms={host_ms:.3f} "
                    f"max_mean_before={before:.5f} predicted_max_mean_after={after:.5f}",
                    start,
                    end,
                    bad,
                )
            old[:] = target
        if stop < len(new):
            self.pending = (stop, new, swaps)
        else:
            self.pending = None
            self.round += 1
            self.last, self.next = self.next, self.next + self.period
            self.limit = self.later


def make_online_rebalance(moes, gp):
    from sglang.srt.environ import envs

    schedule = (
        envs.SGLANG_K31_ONLINE_EPLB_FIRST.get(),
        envs.SGLANG_K31_ONLINE_EPLB_PERIOD.get(),
        envs.SGLANG_K31_ONLINE_EPLB_FIRST_PAIRS.get(),
        envs.SGLANG_K31_ONLINE_EPLB_PAIRS.get(),
    )
    layers, ids, weights = [], [], []
    for moe in moes:
        w = gp.layers[moe.layer_idx].weights
        n = len(moe.gate.weight)
        if (
            gp.rt.world < 2
            or n != gp.rt.world * len(w.fc1[0])
            or moe._k3_id_map is not None
            or moe.topk.enable_waterfill
            or (moe._front_w is not None and not moe._front_is_ep_pair)
        ):
            raise ValueError("Expected linear EP shards with no other expert remapping")
        moe._k3_id_map = torch.arange(
            n, dtype=torch.int32, device=moe.gate.weight.device
        )
        moe.topk.forward = _unfused_topk(moe)
        layers.append(online_layer(moe, w))
        ids.append(moe.layer_idx)
        weights.append(w)
    manager = K31Rebalance(
        layers,
        gp.rt.group,
        schedule,
        gp.problem.top_k,
        ids,
        envs.SGLANG_K31_ONLINE_EPLB_LAYERS.get(),
    )
    picks = {id(w): manager.stats.picks[i] for i, w in enumerate(weights)}
    for session in gp.rt.sessions.values():
        session.bind_online_picks(picks)
    return manager


def with_online_rebalance(forward, manager):
    @wraps(forward)
    def run(forward_batch, *args, **kwargs):
        mode = forward_batch.forward_mode
        advance = not forward_batch.is_extend_in_batch and (
            mode.is_decode_or_idle() or mode.is_target_verify()
        )
        if advance:
            manager.start()
        output = forward(forward_batch, *args, **kwargs)
        if advance:
            manager.on_forward_pass_end()
        return output

    return run
