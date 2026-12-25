"""Loop state that crosses a pipeline cut inside GLM LoopLM's loop region.

A cut there separates a later cycle from the cycle-0 slots it attends, and leaves
a cycle's damp blend open. The stage that produces such a tensor publishes it as
soon as it exists, and the stage that uses it reads it directly
(``distributed/pp_stage_reads.py``). The stages between never see it, and the
hand-off to the next stage stays that of a model without a loop.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Iterator, Optional, Sequence, Tuple

import torch

from sglang.srt.configs.glm_loop import GlmLoopLayout, resolve_glm_loop_layout
from sglang.srt.configs.model_config import dsa_layer_skips_topk, get_dsa_index_topk
from sglang.srt.configs.pp_partition import PPStageSpan
from sglang.srt.distributed import get_pp_stage_span
from sglang.srt.distributed.pp_stage_reads import (
    StageField,
    StageReadPlan,
    StageReads,
)
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv.router import KVLayerRouter
    from sglang.srt.models.glm_loop import GlmLoopState


def cycle_input_field(cycle: int) -> str:
    return f"cycle_input_{cycle}"


def cycle_beta_field(cycle: int) -> str:
    return f"cycle_beta_{cycle}"


def topk_field(anchor: int) -> str:
    return f"topk_{anchor}"


def kv_field(slot: int) -> str:
    return f"kv_{slot}"


def cycle0_topk_anchors(config, layout: GlmLoopLayout) -> Dict[int, int]:
    """Cycle-0 slot -> the slot whose Top-K tensor it attends. The first loop
    slot stands for a chain that enters the loop from the prelude."""
    anchors = {}
    anchor = layout.first_cycle_start
    for slot in range(anchor, anchor + layout.loop_layers):
        if not dsa_layer_skips_topk(config, slot):
            anchor = slot
        anchors[slot] = anchor
    return anchors


def loop_fields_used(
    layout: GlmLoopLayout, anchors: Dict[int, int], *, span: PPStageSpan
) -> Dict[str, Tuple[int, int]]:
    """The fields the stage running ``span`` reads from earlier ones, in the order
    it uses them: name -> (producing slot, first slot here that uses it). The slot
    ``first_coda_slot`` stands for the blend that closes the loop. Every field is
    produced and used by an attention half, at a slot the stage owns KV for."""
    start, end = span.start_layer, span.end_layer
    used = {}

    def use(name, *, producer, slot):
        if producer < start:
            used.setdefault(name, (producer, slot))

    for slot in range(start, end + 1):
        if slot in _closing_boundaries(layout, span=span):
            opened = slot - layout.loop_layers
            cycle = layout.cycle_index(opened)
            use(cycle_input_field(cycle), producer=opened, slot=slot)
            use(cycle_beta_field(cycle), producer=opened, slot=slot)
        if slot == end or not layout.is_loop_slot(slot):
            continue
        prefix_slot = layout.first_cycle_start + layout.loop_offset(slot)
        anchor = anchors[prefix_slot]
        if layout.cycle_index(slot) > 0:
            use(topk_field(anchor), producer=anchor, slot=slot)
            use(kv_field(prefix_slot), producer=prefix_slot, slot=slot)
        elif slot == start:
            # The Top-K chain of the slot before the cut.
            use(topk_field(anchor), producer=anchor, slot=slot)
    return used


def _closing_boundaries(layout: GlmLoopLayout, *, span: PPStageSpan) -> Tuple[int, ...]:
    """The boundaries where this stage commits the cycle that ends there: a cycle
    at the attention half that opens the next one, the last cycle on the stage
    that runs the FFN half of the last loop slot."""
    return tuple(
        slot
        for slot in layout.region_boundaries[1:]
        if (
            span.runs_attention(slot)
            if slot < layout.first_coda_slot
            else span.runs_ffn(slot - 1)
        )
    )


def _production_order(layout: GlmLoopLayout) -> Iterator[str]:
    for slot in range(layout.first_cycle_start, layout.first_coda_slot):
        if slot in layout.cycle_starts:
            yield cycle_input_field(layout.cycle_index(slot))
            yield cycle_beta_field(layout.cycle_index(slot))
        yield topk_field(slot)
        yield kv_field(slot)


def loop_stage_read_plan(
    layout: GlmLoopLayout,
    anchors: Dict[int, int],
    *,
    stages: Sequence[PPStageSpan],
    hidden_size: int,
    hidden_dtype: torch.dtype,
    index_topk: int,
    kv_row_bytes: int,
    max_rows: int,
) -> Optional[StageReadPlan]:
    """Which stage reads which loop tensor from which, for the slot halves each of
    ``stages`` runs; None when no cut is inside the loop region."""

    def field(name: str) -> StageField:
        if name.startswith("kv_"):
            return StageField(name, (kv_row_bytes // 8,), torch.int64)
        if name.startswith("topk_"):
            return StageField(name, (index_topk,), torch.int32)
        width = 1 if name.startswith("cycle_beta_") else hidden_size
        return StageField(name, (width,), hidden_dtype)

    wanted, readable = [], set()
    owner = {
        slot: rank
        for rank, span in enumerate(stages)
        for slot in range(span.start_layer, span.end_layer)
    }
    produced_by = {}
    for span in stages:
        by_source: Dict[int, Tuple[str, ...]] = {}
        used = loop_fields_used(layout, anchors, span=span)
        for name, (producer, _) in used.items():
            source = owner[producer]
            by_source[source] = (*by_source.get(source, ()), name)
            produced_by[name] = source
            readable.add(name)
        wanted.append(by_source)
    if not readable:
        return None
    published = [[] for _ in stages]
    for name in _production_order(layout):
        if name in readable:
            published[produced_by[name]].append(field(name))
    return StageReadPlan(
        published=tuple(tuple(fields) for fields in published),
        wanted=tuple(wanted),
        max_rows=max_rows,
    )


def pipeline_loop_read_plan(
    config,
    *,
    pp_size: int,
    hidden_dtype: torch.dtype,
    kv_row_bytes: int,
    max_rows: int,
) -> Optional[StageReadPlan]:
    """`loop_stage_read_plan` for the pipeline's layer split."""
    layout = resolve_glm_loop_layout(config)
    if layout is None or layout.cycles <= 1:
        return None
    return loop_stage_read_plan(
        layout,
        cycle0_topk_anchors(config, layout),
        stages=[
            get_pp_stage_span(layout.effective_layers, rank, pp_size)
            for rank in range(pp_size)
        ],
        hidden_size=config.hidden_size,
        hidden_dtype=hidden_dtype,
        index_topk=get_dsa_index_topk(config),
        kv_row_bytes=kv_row_bytes,
        max_rows=max_rows,
    )


def _row_words(kv_layers: KVLayerRouter, slot: int) -> torch.Tensor:
    """The layer's KV as ``[token slots, row_bytes / 8]`` int64 words."""
    return kv_layers.layer(slot).key().flatten(1).view(torch.int64)


class LoopStageLinks:
    """One stage's side of the loop state that crosses stages; idle when no cut is
    inside the loop region and in warm-up forwards, which run stage by stage."""

    def __init__(
        self, *, layout: GlmLoopLayout, anchors: Dict[int, int], span: PPStageSpan
    ):
        start, end = span.start_layer, span.end_layer
        self._layout = layout
        self._used = loop_fields_used(layout, anchors, span=span)
        self._start = start
        # A later cycle's slots here whose cycle-0 Top-K an earlier stage selected.
        self._remote_topk = {
            layout.loop_offset(slot): topk_field(
                anchors[layout.first_cycle_start + layout.loop_offset(slot)]
            )
            for slot in range(start, end)
            if layout.is_loop_slot(slot)
            and layout.cycle_index(slot) > 0
            and layout.first_cycle_start + layout.loop_offset(slot) < start
        }
        self._chain_topk = (
            topk_field(anchors[start])
            if start in anchors and anchors[start] < start
            else None
        )
        self._cut_inside_loop = layout.first_cycle_start < end < layout.first_coda_slot
        self._reads: Optional[StageReads] = None

    @property
    def connected(self) -> bool:
        return self._reads is not None

    def attach(self, reads: StageReads) -> None:
        self._reads = reads

    def open(
        self,
        proxy: Optional[PPProxyTensors],
        *,
        state: GlmLoopState,
        kv_layers: KVLayerRouter,
        loc: torch.Tensor,
    ) -> Optional[PPProxyTensors]:
        """Start reading what this forward uses of earlier stages, and return the
        hand-off the base model's forward reads."""
        self._reads.begin_batch()
        state.links = self
        if not self._used:
            return proxy
        landed = self._reads.read(
            rows=loc.shape[0],
            device=loc.device,
            stores={
                name: (_row_words(kv_layers, producer), loc)
                for name, (producer, _) in self._used.items()
                if name == kv_field(producer)
            },
        )
        tensors = {name: tensor for name, (tensor, _) in landed.items()}
        for name, (_, slot) in self._used.items():
            state.arrivals.setdefault(slot, []).append(landed[name][1])
        return self._install(proxy, state=state, tensors=tensors)

    def open_dummy(
        self,
        proxy: Optional[PPProxyTensors],
        *,
        state: GlmLoopState,
        index_topk: int,
    ) -> Optional[PPProxyTensors]:
        """Zeros instead of the reads, for a warm-up forward."""
        if not self._used:
            return proxy
        hidden = proxy["hidden_states"]
        rows = hidden.shape[0]
        tensors = {}
        for name in self._used:
            if name.startswith("topk_"):
                tensors[name] = hidden.new_zeros((rows, index_topk), dtype=torch.int32)
            elif name.startswith("cycle_input_"):
                tensors[name] = torch.zeros_like(hidden)
            elif name.startswith("cycle_beta_"):
                tensors[name] = hidden.new_zeros((rows, 1))
        return self._install(proxy, state=state, tensors=tensors)

    def _install(self, proxy, *, state, tensors) -> PPProxyTensors:
        for name, tensor in tensors.items():
            if name.startswith("cycle_input_"):
                state.cycle_input = tensor
            elif name.startswith("cycle_beta_"):
                state.beta = tensor
        for offset, name in self._remote_topk.items():
            state.cycle0_topk[offset] = tensors[name]
        if self._chain_topk is None:
            return proxy
        return PPProxyTensors(
            {**proxy.tensors, "topk_indices": tensors[self._chain_topk]}
        )

    def trim(self, proxy: PPProxyTensors) -> None:
        """The next stage reads the Top-K chain from the stage that selected it."""
        if self._cut_inside_loop:
            proxy.tensors.pop("topk_indices", None)

    def await_slot(self, slot: int, *, state: GlmLoopState) -> None:
        """Hold the forward stream until the fields first used at ``slot`` are here."""
        for event in state.arrivals.pop(slot, ()):
            self._reads.wait(event)

    def publish_cycle(self, slot: int, *, state: GlmLoopState) -> None:
        """Offer the blend state of the cycle that opens at ``slot``."""
        if slot == self._layout.first_coda_slot:
            return
        cycle = self._layout.cycle_index(slot)
        self._publish(cycle_input_field(cycle), state.cycle_input)
        self._publish(cycle_beta_field(cycle), state.beta)

    def publish_slot(
        self,
        slot: int,
        *,
        topk: Optional[torch.Tensor],
        kv_layers: KVLayerRouter,
        loc: torch.Tensor,
    ) -> None:
        """Offer the Top-K and the new KV rows of a cycle-0 slot that just ran."""
        self._publish(topk_field(slot), topk)
        name = kv_field(slot)
        if self._reads.publishes(name):
            self._reads.publish(name, _row_words(kv_layers, slot), index=loc)

    def _publish(self, name: str, tensor: Optional[torch.Tensor]) -> None:
        if self._reads.publishes(name):
            self._reads.publish(name, tensor)
