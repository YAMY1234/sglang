"""Half-layer pipeline split (SGLANG_PP_HALF_SPLIT): SGLANG_PP_LAYER_PARTITION may give a stage a whole number of
layers plus a half, e.g. 11.5,12,12,12,12,12,12,9.5.

A stage boundary at L + 0.5 cuts layer L between its attention and its FFN: the earlier stage runs L's attention and
keeps L's KV cache and linear-attention state, the next stage runs L's FFN first. So every stage still owns the KV of a
whole range of layers, [ceil(sum before), ceil(sum through)), which get_pp_indices returns as the stage's layer range:
the KV pools, HiCache, the PD transfer and the decode side see the split of those ceilings (12,...,12,9 for the example)
and nothing else. Only the FFN weights and their compute move.
"""

from __future__ import annotations

import functools
import json
import math
import re
import socket
from fractions import Fraction
from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Tuple


class HalfStage(NamedTuple):
    """One stage of a half-layer split. [start, end) are the layers whose attention (and KV) the stage owns.
    ``head_ffn``: the stage first runs the FFN of layer start - 1. ``tail_attn``: layer end - 1 runs its attention
    only; its FFN runs on the next stage."""

    start: int
    end: int
    head_ffn: bool
    tail_attn: bool

    @property
    def build_start(self) -> int:
        """First layer this stage builds a module for (the head FFN's layer, if any)."""
        return self.start - 1 if self.head_ffn else self.start


def parse_partition(text: str) -> List[Fraction]:
    """Stage sizes in layers, whole or .5, from a comma list."""
    sizes = []
    for word in text.split(","):
        try:
            size = Fraction(word.strip())
        except (ValueError, ZeroDivisionError) as err:
            raise ValueError(f"Invalid partition string: {text}") from err
        if size <= 0 or (size * 2).denominator != 1:
            raise ValueError(f"PP stage size {word.strip()!r} in {text!r} is not a positive multiple of 0.5")
        sizes.append(size)
    return sizes


def stage_of(sizes: Sequence[Fraction], num_layers: int, pp_rank: int) -> HalfStage:
    pp_size = len(sizes)
    if sum(sizes) != num_layers:
        raise ValueError(f"sum(partitions)={float(sum(sizes))} does not match num_hidden_layers={num_layers}.")
    lo = sum(sizes[:pp_rank], Fraction(0))
    hi = lo + sizes[pp_rank]
    stage = HalfStage(
        start=math.ceil(lo),
        end=math.ceil(hi),
        head_ffn=lo.denominator != 1,
        tail_attn=hi.denominator != 1,
    )
    if stage.end - stage.start < 1:
        # A stage of one half only (e.g. 0.5) would own no KV layer.
        raise ValueError(f"PP stage {pp_rank} of {pp_size} owns no whole attention layer: {[str(s) for s in sizes]}")
    return stage


def half_stage(num_layers: int, pp_rank: int, pp_size: int, partition: Optional[str]) -> Optional[HalfStage]:
    """This stage of ``partition`` (None without one, or for a single stage, as get_pp_indices ignores it there)."""
    if partition is None or pp_size == 1:
        return None
    sizes = parse_partition(partition)
    if len(sizes) != pp_size:
        raise ValueError(f"{len(sizes)=} does not match {pp_size=}.")
    return stage_of(sizes, num_layers, pp_rank)


def enabled() -> bool:
    from sglang.srt.environ import envs

    return bool(envs.SGLANG_PP_HALF_SPLIT.get())


def kv_layout(sizes: Sequence[Fraction]) -> Tuple[int, ...]:
    """Whole attention (KV) layers per stage."""
    bounds = [math.ceil(sum(sizes[:r], Fraction(0))) for r in range(len(sizes) + 1)]
    return tuple(b - a for a, b in zip(bounds, bounds[1:]))


def partition_for_host(by_host: str, host: str) -> str:
    """The partition of ``host`` from SGLANG_PP_LAYER_PARTITION_BY_HOST, a JSON object host -> partition (every node of a
    prefill group listed with its group's partition). Every partition in it must give the same KV layers per stage: the
    groups share one host KV store and one decode layout, so they may differ only in where the FFN halves run."""
    table = json.loads(by_host)
    layouts = {kv_layout(parse_partition(v)) for v in table.values()}
    if len(layouts) != 1:
        raise ValueError(f"SGLANG_PP_LAYER_PARTITION_BY_HOST: the partitions give different KV layers per stage {sorted(layouts)}")
    for key in (host, host.split(".")[0]):
        if key in table:
            return table[key]
    raise ValueError(f"SGLANG_PP_LAYER_PARTITION_BY_HOST has no partition for host {host!r}")


def partition_string() -> Optional[str]:
    """This process's partition: its host's in SGLANG_PP_LAYER_PARTITION_BY_HOST when that is set, else
    SGLANG_PP_LAYER_PARTITION."""
    from sglang.srt.environ import envs

    by_host = envs.SGLANG_PP_LAYER_PARTITION_BY_HOST.get()
    if by_host:
        return partition_for_host(by_host, socket.gethostname())
    return envs.SGLANG_PP_LAYER_PARTITION.get()


def check_same_partition(pp_group) -> None:
    """Every rank of one pipeline must cut at the same places, or a half layer would run twice or not at all."""
    mine = partition_string()
    seen = pp_group.all_gather_object(mine)
    if any(p != mine for p in seen):
        raise ValueError(f"PP ranks of one pipeline resolved different layer partitions: {seen}")


def current_stage(num_layers: int) -> Optional[HalfStage]:
    """This rank's stage when SGLANG_PP_HALF_SPLIT is on and the partition cuts a layer at either end, else None (the
    whole-layer path, also when the switch is on and every boundary is whole)."""
    if not enabled():
        return None
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    stage = half_stage(num_layers, parallel.pp_rank, parallel.pp_size, partition_string())
    if stage is None or not (stage.head_ffn or stage.tail_attn):
        return None
    return stage


# The submodules of a K3-style decoder layer that belong to its attention half and to its FFN half. The norms and the
# attention-residual scoring parameters of both halves are small and every built layer keeps them.
ATTN_HALF = ("self_attn",)
# block_sparse_moe: the checkpoint's name for the MoE, before the VL wrapper's mapper renames it mlp.
FFN_HALF = ("mlp", "block_sparse_moe")
_LAYER_PARAM = re.compile(r"(?:^|\.)layers\.(\d+)\.([A-Za-z_]+)\.")


def skips_weight(name: str, stage: Optional[HalfStage]) -> Optional[bool]:
    """Whether the loader skips checkpoint weight ``name`` on ``stage``: None when the half split does not decide it
    (not a layer weight, or no half stage), else True / False for a layer weight."""
    if stage is None:
        return None
    m = _LAYER_PARAM.search(name)
    if m is None:
        return None
    layer, module = int(m.group(1)), m.group(2)
    if layer < stage.build_start or layer >= stage.end:
        return True
    if stage.head_ffn and layer == stage.start - 1:
        return module in ATTN_HALF
    if stage.tail_attn and layer == stage.end - 1:
        return module in FFN_HALF
    return False


def make_half_layers(
    num_hidden_layers: int,
    layer_fn: Callable[..., Any],
    stage: HalfStage,
    *,
    prefix: str = "",
    final_read: Optional[Any] = None,
    stage_facts: Callable[[int], Sequence[Any]],
) -> Tuple[Any, int, int]:
    """make_layers for a half stage: builds [stage.build_start, stage.end) in one layer stack, the head FFN's layer
    with ``half="ffn"`` and the tail layer with ``half="attn"`` (each still declares both of its stages, so the stack
    binds its neighbours as for whole layers). Returns (layers, stage.start, stage.end): the KV layer range."""
    from sglang.srt.layers.layer_boundary.factories import check_declared_stages, layer_stack
    from sglang.srt.layers.utils import PPMissingLayer
    from sglang.srt.utils.common import add_prefix
    from sglang.srt.utils.offloader import get_offloader

    import torch

    lo, hi = stage.build_start, stage.end

    def half_of(idx):
        if stage.head_ffn and idx == stage.start - 1:
            return "ffn"
        if stage.tail_attn and idx == stage.end - 1:
            return "attn"
        return None

    def build(stack, idx):
        appended = len(stack.appends)
        layer = layer_fn(idx=idx, prefix=add_prefix(idx, prefix), half=half_of(idx))
        check_declared_stages(stack, appended, stage_facts(idx), f"layer {idx}")
        return layer

    with layer_stack(
        previous_layers=[functools.partial(stage_facts, idx) for idx in reversed(range(lo))],
        next_layers=[functools.partial(stage_facts, idx) for idx in range(hi, num_hidden_layers)],
        final_read=final_read,
    ) as stack:
        modules = torch.nn.ModuleList(
            [PPMissingLayer() for _ in range(lo)]
            + get_offloader().wrap_modules(build(stack, idx) for idx in range(lo, hi))
            + [PPMissingLayer() for _ in range(hi, num_hidden_layers)]
        )
    return modules, stage.start, stage.end
