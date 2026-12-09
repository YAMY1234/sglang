"""SGLANG_TC_TPSUM=1: TEP4 TP sums (attention / GDN / draft out-proj partials, embedding and PLE
reductions) on TRT's plain Lamport one-shot (`tfa.build_tp_sum`, early PDL release), called from
GroupCoordinator.all_reduce. Captured calls only (eager keeps the stock path); the slot is the
captured call count mod 3, as TRT's `_TepTpSumOp`. The workspace is built at the first eligible
eager call, which every rank makes."""
import logging
import os

import torch

logger = logging.getLogger(__name__)
_MAX_ROWS = int(os.environ.get("SGLANG_TC_TPSUM_MAX_ROWS", "16"))
_EARLY = os.environ.get("SGLANG_TC_TPSUM_EARLY", "1") == "1"
_ST = {"op": None, "calls": 0, "rows": set()}


def all_reduce(group, x):
    if not (
        group.world_size == 4
        and x.dtype is torch.bfloat16
        and x.dim() == 2
        and x.shape[1] == 2560
        and 1 <= x.shape[0] <= _MAX_ROWS
    ):
        return None
    import torch.distributed as dist

    # The vendored workspace rendezvous runs over the default (WORLD) group: one TEP4 instance.
    if dist.get_world_size() != 4 or group.rank_in_group != dist.get_rank():
        return None
    from sglang.srt.distributed.device_communicators.tep_tpsum import tfa

    capturing = torch.cuda.is_current_stream_capturing()
    if _ST["op"] is None:
        if capturing:
            return None
        _ST["op"] = tfa.build_tp_sum(dist.get_rank(), True, early=_EARLY)
        logger.warning(
            f"TC_TPSUM_BUILT rank={dist.get_rank()} max_rows={_MAX_ROWS} early={_ST['op'].early}"
        )
    if not capturing:
        return None
    x = x.contiguous()
    slot = _ST["calls"] % tfa.SLOTS
    _ST["calls"] += 1
    if x.shape[0] not in _ST["rows"]:
        _ST["rows"].add(x.shape[0])
        logger.warning(f"TC_TPSUM_ENGAGED rows={x.shape[0]}")
    return _ST["op"](x, slot)
