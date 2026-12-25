"""Pipeline stage boundaries that may fall between a layer's attention and its FFN.

``SGLANG_PP_LAYER_PARTITION`` gives each stage's layer count. A count may end in
``.5``: the cut then falls inside a layer, after its attention half (input norm,
attention, its residual add) and before its FFN half (post-attention norm, MLP or
MoE, its residual add). A stage keeps KV only for the layers whose attention it
runs, so its ``[start_layer, end_layer)`` counts attention halves.
"""

from __future__ import annotations

import enum
import re
from fractions import Fraction
from typing import Optional, Tuple, Union

import msgspec

LayerCount = Union[int, float]

_DECIMAL_RE = re.compile(r"\d+\.\d+")


class LayerHalves(enum.Enum):
    """The halves of one decoder layer a pipeline stage runs."""

    FULL = "full"
    ATTENTION = "attention"
    FFN = "ffn"

    @property
    def runs_attention(self) -> bool:
        return self is not LayerHalves.FFN

    @property
    def runs_ffn(self) -> bool:
        return self is not LayerHalves.ATTENTION


class PPStageSpan(msgspec.Struct, frozen=True):
    """One stage's layer halves ``[start_half, end_half)``: half ``2 * i`` is layer
    ``i``'s attention, ``2 * i + 1`` its FFN."""

    start_half: int
    end_half: int

    @classmethod
    def whole(cls, start_layer: int, end_layer: int) -> PPStageSpan:
        return cls(2 * start_layer, 2 * end_layer)

    @property
    def start_layer(self) -> int:
        """The first layer whose attention, and so whose KV, this stage owns."""
        return (self.start_half + 1) // 2

    @property
    def end_layer(self) -> int:
        return (self.end_half + 1) // 2

    @property
    def layers(self) -> range:
        """Every layer this stage runs a half of, in order."""
        return range(self.start_half // 2, self.end_layer)

    @property
    def cuts_a_layer(self) -> bool:
        return bool(self.start_half % 2 or self.end_half % 2)

    def runs_attention(self, layer: int) -> bool:
        return self.start_half <= 2 * layer < self.end_half

    def runs_ffn(self, layer: int) -> bool:
        return self.start_half <= 2 * layer + 1 < self.end_half

    def halves_of(self, layer: int) -> Optional[LayerHalves]:
        attention, ffn = self.runs_attention(layer), self.runs_ffn(layer)
        if attention and ffn:
            return LayerHalves.FULL
        if attention:
            return LayerHalves.ATTENTION
        return LayerHalves.FFN if ffn else None


def _parse_layer_count(token: str, partition: str) -> LayerCount:
    try:
        return int(token)
    except ValueError:
        pass
    if _DECIMAL_RE.fullmatch(token.strip()) is None:
        raise ValueError(f"Invalid partition string: {partition}")
    count = Fraction(token.strip())
    if (2 * count).denominator != 1:
        raise ValueError(
            f"SGLANG_PP_LAYER_PARTITION={partition} cuts a layer at {token.strip()}: "
            "a stage may end only between layers or between a layer's attention "
            "and its FFN, so each count is whole or ends in .5"
        )
    return int(count) if count.denominator == 1 else float(count)


def parse_pp_layer_partition(partition: str, pp_size: int) -> Tuple[LayerCount, ...]:
    """Each stage's layer count; a half count is a float, a whole one an int."""
    counts = tuple(
        _parse_layer_count(token, partition) for token in partition.split(",")
    )
    if len(counts) != pp_size:
        raise ValueError(f"{len(counts)=} does not match {pp_size=}.")
    if cuts_layers(counts) and any(count < 1 for count in counts):
        # A half-layer stage of 0.5 would run one half and own no KV layer.
        raise ValueError(
            f"SGLANG_PP_LAYER_PARTITION={partition} gives a stage less than one "
            "layer; with half layers every stage needs at least one"
        )
    return counts


def cuts_layers(counts: Optional[Tuple[LayerCount, ...]]) -> bool:
    """Whether a partition puts a stage boundary inside a layer."""
    return counts is not None and any(isinstance(count, float) for count in counts)


def stage_span(counts: Tuple[LayerCount, ...], pp_rank: int) -> PPStageSpan:
    start = sum(counts[:pp_rank])
    return PPStageSpan(round(2 * start), round(2 * (start + counts[pp_rank])))
