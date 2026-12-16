from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

import msgspec

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator


class DraftTPExecution(Enum):
    # All projections consume the same token rows within one TP group.
    SINGLE_GROUP = "single_group"
    # The model handles the target's attention/FFN row-layout transitions.
    TARGET_LAYOUT = "target_layout"
    # DRTP1: in a TEP layout, every TP rank runs the whole draft layer at TP1 / EP1 (size-1 group);
    # the model keeps its LM head on the target's TP group. Other layouts fall back to TARGET_LAYOUT.
    REPLICATED = "replicated"


class DraftParallelSpec(msgspec.Struct, frozen=True, kw_only=True):
    tp_execution: DraftTPExecution


class DraftParallelLayout(msgspec.Struct, frozen=True, kw_only=True):
    """Resolved before construction and valid for the worker's group lifetime."""

    tp_group: GroupCoordinator | None
    attn_tp_size: int
    disable_cp: bool = False
    # DRTP1: the draft is replicated per rank (tp_group is the size-1 draft_solo group).
    replicated: bool = False

    @property
    def local_dp(self) -> bool:
        return self.tp_group is not None
