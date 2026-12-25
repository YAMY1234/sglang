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
from sglang.srt.distributed import get_pp_indices
from sglang.srt.distributed.pp_stage_reads import (
    PREFIX_IDS,
    PREFIX_RING_DEPTH,
    StageField,
    StageReadPlan,
    StageReads,
)
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv.router import KVLayerRouter
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.glm_loop import GlmLoopState


def cycle_input_field(cycle: int) -> str:
    return f"cycle_input_{cycle}"


def cycle_beta_field(cycle: int) -> str:
    return f"cycle_beta_{cycle}"


def topk_field(anchor: int) -> str:
    return f"topk_{anchor}"


def topk_rows_field(anchor: int) -> str:
    """The anchor's Top-K as rows of the batch's whole prefix, for a later cycle
    that attends cycle-0 KV fetched whole from another stage."""
    return f"topk_rows_{anchor}"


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
    layout: GlmLoopLayout,
    anchors: Dict[int, int],
    *,
    start: int,
    end: int,
    topk_rows: bool = False,
) -> Dict[str, Tuple[int, int]]:
    """The fields the stage ``[start, end)`` reads from earlier ones, in the order
    it uses them: name -> (producing slot, first slot here that uses it). The slot
    ``first_coda_slot`` stands for the blend that closes the loop. With
    ``topk_rows`` a later cycle whose cycle-0 KV is another stage's reads its
    Top-K as rows of that KV fetched whole; the chain keeps pool slots."""
    used = {}

    def use(name, *, producer, slot):
        if producer < start:
            used.setdefault(name, (producer, slot))

    for slot in range(start, end + 1):
        if slot in _closing_boundaries(layout, start=start, end=end):
            opened = slot - layout.loop_layers
            cycle = layout.cycle_index(opened)
            use(cycle_input_field(cycle), producer=opened, slot=slot)
            use(cycle_beta_field(cycle), producer=opened, slot=slot)
        if slot == end or not layout.is_loop_slot(slot):
            continue
        prefix_slot = layout.first_cycle_start + layout.loop_offset(slot)
        anchor = anchors[prefix_slot]
        if layout.cycle_index(slot) > 0:
            rows = topk_rows and prefix_slot < start
            name = topk_rows_field(anchor) if rows else topk_field(anchor)
            use(name, producer=anchor, slot=slot)
            use(kv_field(prefix_slot), producer=prefix_slot, slot=slot)
        elif slot == start:
            # The Top-K chain of the slot before the cut.
            use(topk_field(anchor), producer=anchor, slot=slot)
    return used


def _closing_boundaries(
    layout: GlmLoopLayout, *, start: int, end: int
) -> Tuple[int, ...]:
    """The boundaries where this stage commits the cycle that ends there. A stage
    that ends at the coda commits the last cycle itself."""
    return tuple(
        slot
        for slot in layout.region_boundaries[1:]
        if (
            start <= slot < end
            if slot < layout.first_coda_slot
            else start < slot <= end
        )
    )


def _production_order(layout: GlmLoopLayout) -> Iterator[str]:
    for slot in range(layout.first_cycle_start, layout.first_coda_slot):
        if slot in layout.cycle_starts:
            yield cycle_input_field(layout.cycle_index(slot))
            yield cycle_beta_field(layout.cycle_index(slot))
        yield topk_field(slot)
        yield topk_rows_field(slot)
        yield kv_field(slot)


def prefix_uses(layout: GlmLoopLayout, *, start: int, end: int) -> Dict[str, int]:
    """The KV fields of earlier stages the stage ``[start, end)`` attends ->
    the last slot here that attends it."""
    last = {}
    for slot in range(start, end):
        if layout.is_loop_slot(slot) and layout.cycle_index(slot) > 0:
            prefix_slot = layout.first_cycle_start + layout.loop_offset(slot)
            if prefix_slot < start:
                last[kv_field(prefix_slot)] = slot
    return last


def loop_stage_read_plan(
    layout: GlmLoopLayout,
    anchors: Dict[int, int],
    *,
    stages: Sequence[Tuple[int, int]],
    hidden_size: int,
    hidden_dtype: torch.dtype,
    index_topk: int,
    kv_row_bytes: int,
    max_rows: int,
    max_prefix_rows: Optional[int] = None,
    topk_rows: bool = False,
    prefix_ring_depth: int = PREFIX_RING_DEPTH,
) -> Optional[StageReadPlan]:
    """Which stage reads which loop tensor from which, for effective-slot ranges
    ``stages``; None when no cut is inside the loop region. With
    ``max_prefix_rows`` a stage reads cycle-0 KV as whole prefixes, and with
    ``topk_rows`` the Top-K that attends them as their rows (`loop_fields_used`):
    for kernels whose Top-K holds pool slots."""
    if topk_rows and max_prefix_rows is None:
        raise ValueError("Top-K rows index cycle-0 KV read as whole prefixes")

    def field(name: str) -> StageField:
        if name.startswith("kv_"):
            return StageField(name, (kv_row_bytes // 8,), torch.int64)
        if name.startswith("topk_"):
            return StageField(name, (index_topk,), torch.int32)
        width = 1 if name.startswith("cycle_beta_") else hidden_size
        return StageField(name, (width,), hidden_dtype)

    wanted, prefix_wanted, readable = [], [], set()
    owner = {
        slot: rank
        for rank, (start, end) in enumerate(stages)
        for slot in range(start, end)
    }
    produced_by = {}
    for start, end in stages:
        by_source: Dict[int, Tuple[str, ...]] = {}
        prefixes: Dict[int, Tuple[StageField, ...]] = {}
        used = loop_fields_used(
            layout, anchors, start=start, end=end, topk_rows=topk_rows
        )
        for name, (producer, _) in used.items():
            source = owner[producer]
            if max_prefix_rows is not None and name == kv_field(producer):
                prefixes[source] = (*prefixes.get(source, ()), field(name))
                continue
            by_source[source] = (*by_source.get(source, ()), name)
            produced_by[name] = source
            readable.add(name)
        last_use = prefix_uses(layout, start=start, end=end)
        for source, fields in prefixes.items():
            # The source's pool ids of the batch, which the reader gathers by.
            by_source[source] = (PREFIX_IDS.name, *by_source.get(source, ()))
            # In the order the source produces them, which both sides count in.
            fields = tuple(sorted(fields, key=lambda f: used[f.name][0]))
            prefixes[source] = fields
            # A ring buffer takes a field only after the forward's last use of
            # the one ``depth`` before it, which must precede its own first use.
            for earlier, later in zip(fields, fields[prefix_ring_depth:]):
                if last_use[earlier.name] >= used[later.name][1]:
                    raise ValueError(
                        f"GLM LoopLM prefix reads: the stage of slots [{start}, "
                        f"{end}) attends {later.name} before its last use of "
                        f"{earlier.name}, so a ring of {prefix_ring_depth} "
                        "buffers cannot hold both; unset "
                        "SGLANG_ENABLE_PP_LOOP_PREFIX_READS for this layout"
                    )
        wanted.append(by_source)
        prefix_wanted.append(prefixes)
    if not readable and not any(prefix_wanted):
        return None
    published = [[] for _ in stages]
    for source in {source for prefixes in prefix_wanted for source in prefixes}:
        published[source].append(PREFIX_IDS)
    for name in _production_order(layout):
        if name in readable:
            published[produced_by[name]].append(field(name))
    return StageReadPlan(
        published=tuple(tuple(fields) for fields in published),
        wanted=tuple(wanted),
        max_rows=max_rows,
        prefix_wanted=tuple(prefix_wanted),
        max_prefix_rows=max_prefix_rows or 0,
        prefix_ring_depth=prefix_ring_depth,
    )


def pipeline_loop_read_plan(
    config,
    *,
    pp_size: int,
    hidden_dtype: torch.dtype,
    kv_row_bytes: int,
    max_rows: int,
    max_prefix_rows: Optional[int] = None,
    topk_rows: bool = False,
) -> Optional[StageReadPlan]:
    """`loop_stage_read_plan` for the pipeline's layer split."""
    layout = resolve_glm_loop_layout(config)
    if layout is None or layout.cycles <= 1:
        return None
    return loop_stage_read_plan(
        layout,
        cycle0_topk_anchors(config, layout),
        stages=[
            get_pp_indices(layout.effective_layers, rank, pp_size)
            for rank in range(pp_size)
        ],
        hidden_size=config.hidden_size,
        hidden_dtype=hidden_dtype,
        index_topk=get_dsa_index_topk(config),
        kv_row_bytes=kv_row_bytes,
        max_rows=max_rows,
        max_prefix_rows=max_prefix_rows,
        topk_rows=topk_rows,
    )


def batch_token_ids(
    forward_batch: ForwardBatch, *, req_to_token: torch.Tensor
) -> torch.Tensor:
    """The pool ids of every token the batch's requests hold, request by request
    from position 0: the RAGGED row order (``dsa_loop._ragged_token_ids``).
    Built on the device with no host sync."""
    lens = forward_batch.seq_lens.to(torch.int64)
    total = int(forward_batch.seq_lens_cpu.sum())
    starts = torch.cumsum(lens, 0) - lens
    rows = torch.repeat_interleave(
        forward_batch.req_pool_indices, lens, output_size=total
    )
    positions = torch.arange(total, device=lens.device) - torch.repeat_interleave(
        starts, lens, output_size=total
    )
    return req_to_token[rows, positions]


def _row_words(kv_layers: KVLayerRouter, slot: int) -> torch.Tensor:
    """The layer's KV as ``[token slots, row_bytes / 8]`` int64 words."""
    return kv_layers.layer(slot).key().flatten(1).view(torch.int64)


class LoopStageLinks:
    """One stage's side of the loop state that crosses stages; idle when no cut is
    inside the loop region and in warm-up forwards, which run stage by stage."""

    def __init__(
        self, *, layout: GlmLoopLayout, anchors: Dict[int, int], start: int, end: int
    ):
        self._layout = layout
        self._anchors = anchors
        self._start = start
        self._end = end
        # A later cycle's slots here whose cycle-0 KV is an earlier stage's, by
        # loop offset -> the anchor of their Top-K.
        self._remote_anchors = {
            layout.loop_offset(slot): anchors[
                layout.first_cycle_start + layout.loop_offset(slot)
            ]
            for slot in range(start, end)
            if layout.is_loop_slot(slot)
            and layout.cycle_index(slot) > 0
            and layout.first_cycle_start + layout.loop_offset(slot) < start
        }
        self._use_fields(topk_rows=False)
        self._chain_topk = (
            topk_field(anchors[start])
            if start in anchors and anchors[start] < start
            else None
        )
        self._cut_inside_loop = layout.first_cycle_start < end < layout.first_coda_slot
        self._reads: Optional[StageReads] = None
        # Slot -> the KV fields read whole whose last use here it is.
        self._prefix_released: Dict[int, Tuple[str, ...]] = {}
        # A pool layer whose row layout the fetched layers take; None without any.
        self._prefix_like: Optional[int] = None
        self._publishes_whole_prefix = False

    def _use_fields(self, *, topk_rows: bool) -> None:
        self._used = loop_fields_used(
            self._layout,
            self._anchors,
            start=self._start,
            end=self._end,
            topk_rows=topk_rows,
        )
        name = topk_rows_field if topk_rows else topk_field
        self._remote_topk = {
            offset: name(anchor) for offset, anchor in self._remote_anchors.items()
        }

    @property
    def connected(self) -> bool:
        return self._reads is not None

    @property
    def uses_whole_prefix(self) -> bool:
        """Whether `open` takes the number of rows of every token the batch holds."""
        return self._prefix_like is not None or self._publishes_whole_prefix

    @property
    def publishes_whole_prefix(self) -> bool:
        """Whether `open` takes the pool ids of every token the batch holds."""
        return self._publishes_whole_prefix

    def attach(self, reads: StageReads) -> None:
        self._reads = reads
        self._use_fields(
            topk_rows=any(
                reads.reads(topk_rows_field(anchor))
                for anchor in self._remote_anchors.values()
            )
        )
        released = {}
        last_use = prefix_uses(self._layout, start=self._start, end=self._end)
        for name, slot in last_use.items():
            if reads.reads_prefix(name):
                released[slot] = (*released.get(slot, ()), name)
                self._prefix_like = self._used[name][0]
        self._prefix_released = released
        self._publishes_whole_prefix = any(
            reads.publishes_prefix(kv_field(slot))
            or reads.publishes(topk_rows_field(slot))
            for slot in range(self._start, self._end)
        )

    def open(
        self,
        proxy: Optional[PPProxyTensors],
        *,
        state: GlmLoopState,
        kv_layers: KVLayerRouter,
        loc: torch.Tensor,
        token_ids: Optional[torch.Tensor] = None,
        prefix_rows: int = 0,
    ) -> Optional[PPProxyTensors]:
        """Start reading what this forward uses of earlier stages, and return the
        hand-off the base model's forward reads. ``prefix_rows`` counts every
        token the batch holds when `uses_whole_prefix`, and ``token_ids`` is
        their `batch_token_ids` when `publishes_whole_prefix`."""
        self._reads.begin_batch()
        state.links = self
        state.token_ids = token_ids
        if self._reads.publishes(PREFIX_IDS.name):
            self._reads.publish(PREFIX_IDS.name, token_ids)
        if not self._used:
            return proxy
        landed = self._reads.read(
            rows=loc.shape[0],
            prefix_rows=prefix_rows,
            device=loc.device,
            stores={
                name: (_row_words(kv_layers, producer), loc)
                for name, (producer, _) in self._used.items()
                if name == kv_field(producer) and not self._reads.reads_prefix(name)
            },
        )
        tensors = {name: tensor for name, (tensor, _) in landed.items()}
        for name, (_, arrived) in landed.items():
            state.arrivals.setdefault(self._used[name][1], []).append(arrived)
        if self._prefix_like is not None:
            # The pool still holds this stage's copy of the layer; only its
            # layout is used.
            like = kv_layers.layer(self._prefix_like).key()
            state.prefix_bank.num_rows = prefix_rows
            self._land_prefix(self._reads.read_prefix(), state=state, like=like)
        return self._install(proxy, state=state, tensors=tensors)

    def _land_prefix(self, landed, *, state: GlmLoopState, like: torch.Tensor) -> None:
        """Hand the attention each fetched layer, viewed like the pool layer
        ``like``, and the forward the event to wait on at its first use."""
        for name, (words, arrived) in landed.items():
            producer, slot = self._used[name]
            state.prefix_bank.layers[producer] = words.view(like.dtype).view(
                -1, *like.shape[1:]
            )
            state.arrivals.setdefault(slot, []).append(arrived)

    def release_slot(
        self, slot: int, *, state: GlmLoopState, kv_layers: KVLayerRouter
    ) -> None:
        """After ``slot`` ran: the fields read whole it used last free their
        buffers for the reads that wait for them."""
        for name in self._prefix_released.get(slot, ()):
            like = kv_layers.layer(self._prefix_like).key()
            self._land_prefix(self._reads.release_prefix(name), state=state, like=like)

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
        token_ids: Optional[torch.Tensor],
    ) -> None:
        """Offer the Top-K and the KV of a cycle-0 slot that just ran: its new
        rows ``loc``, or, when read whole, its pool for the reader to gather the
        batch's rows from, and the Top-K as rows of that whole prefix ``token_ids``
        when a reader attends it."""
        self._publish(topk_field(slot), topk)
        name = topk_rows_field(slot)
        if self._reads.publishes(name):
            self._reads.publish_rows(
                name,
                topk,
                token_ids=token_ids,
                num_slots=kv_layers.layer(slot).key().shape[0],
            )
        name = kv_field(slot)
        if self._reads.publishes_prefix(name):
            self._reads.publish_prefix(name)
        elif self._reads.publishes(name):
            self._reads.publish(name, _row_words(kv_layers, slot), index=loc)

    def prefix_sources(self, *, kv_layers: KVLayerRouter) -> Dict[str, torch.Tensor]:
        """This stage's pool layer of each cycle-0 slot, as the KV field a later
        stage may read whole."""
        return {
            kv_field(slot): _row_words(kv_layers, slot)
            for slot in range(self._start, self._end)
            if self._layout.is_loop_slot(slot) and self._layout.cycle_index(slot) == 0
        }

    def _publish(self, name: str, tensor: Optional[torch.Tensor]) -> None:
        if self._reads.publishes(name):
            self._reads.publish(name, tensor)
