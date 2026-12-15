from __future__ import annotations

import os
from contextlib import nullcontext
from enum import IntEnum
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Optional

import msgspec
import torch
import torch.nn.functional as F
from torch import nn


class CorrectorFirstSlotOverlap(IntEnum):
    """Where the DFLASH corrector's batched rollout runs its first slot's layers.

    OFF: after the candidate pool step
    SERIAL: before the pool step, on the same stream
    STREAM: on a side stream beside the pool step in the draft cuda graph
    """

    OFF = 0
    SERIAL = 1
    STREAM = 2


class _CorrectorWord(msgspec.Struct, frozen=True):
    """One of the corrector's own words; parsed as EnvBool / EnvInt parse them."""

    name: str
    default: int
    is_bool: bool

    def get(self):
        value = os.getenv(self.name)
        if value is None:
            return bool(self.default) if self.is_bool else self.default
        if not self.is_bool:
            return int(value)
        value = value.lower()
        if value in ("true", "1", "yes", "y"):
            return True
        if value in ("false", "0", "no", "n"):
            return False
        raise ValueError(f'"{value}" is not a valid boolean value')


class _CorrectorEnvs(msgspec.Struct, frozen=True):
    SGLANG_DFLASH_CORRECTOR_BATCHED_ROLLOUT: _CorrectorWord
    SGLANG_DFLASH_CORRECTOR_PACKED_POOL: _CorrectorWord
    SGLANG_DFLASH_CORRECTOR_FIRST_SLOT_OVERLAP: _CorrectorWord


_corrector_envs = _CorrectorEnvs(
    SGLANG_DFLASH_CORRECTOR_BATCHED_ROLLOUT=_CorrectorWord(
        "SGLANG_DFLASH_CORRECTOR_BATCHED_ROLLOUT", 0, True
    ),
    SGLANG_DFLASH_CORRECTOR_PACKED_POOL=_CorrectorWord(
        "SGLANG_DFLASH_CORRECTOR_PACKED_POOL", 0, True
    ),
    SGLANG_DFLASH_CORRECTOR_FIRST_SLOT_OVERLAP=_CorrectorWord(
        "SGLANG_DFLASH_CORRECTOR_FIRST_SLOT_OVERLAP",
        int(CorrectorFirstSlotOverlap.OFF),
        False,
    ),
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch


def _domino_gru_cell(
    prefix_gru: nn.GRU, input: torch.Tensor, hidden: torch.Tensor
) -> torch.Tensor:
    """Run one feedback token without cuDNN's per-call weight packing."""
    return torch.ops.aten.gru_cell.default(
        input,
        hidden,
        prefix_gru.weight_ih_l0,
        prefix_gru.weight_hh_l0,
        prefix_gru.bias_ih_l0 if prefix_gru.bias else None,
        prefix_gru.bias_hh_l0 if prefix_gru.bias else None,
    )


# A full-vocab gather is one collective; the candidate pool takes four
# all-gathers and an all-reduce. Eager stays launch bound until the gathered
# logits are large, while a captured graph pays only GPU time.
_DOMINO_TP_FULL_BASE_LOGITS_MAX_BYTES = 96 * 1024 * 1024


def _domino_prefers_tp_candidate_pool(
    *, batch_size: int, full_base_logits_bytes: int, in_cuda_graph: bool
) -> bool:
    if in_cuda_graph:
        return batch_size > 1
    return full_base_logits_bytes > _DOMINO_TP_FULL_BASE_LOGITS_MAX_BYTES


def _domino_tp_first_ids(
    local_logits: torch.Tensor,
    *,
    org_vocab_start: int,
    num_org: int,
    tp_group,
) -> torch.Tensor:
    """Select the full-vocab first argmax from contiguous vocab shards."""
    local_max, local_arg = torch.max(local_logits[:, :num_org], dim=-1)
    local_ids = local_arg.to(torch.int64) + int(org_vocab_start)
    tp_size = int(tp_group.world_size)
    batch_size = int(local_logits.shape[0])
    gathered_max = torch.empty(
        (tp_size * batch_size,), dtype=local_max.dtype, device=local_max.device
    )
    gathered_ids = torch.empty(
        (tp_size * batch_size,), dtype=torch.int64, device=local_max.device
    )
    tp_group.all_gather_into_tensor(gathered_max, local_max.contiguous())
    tp_group.all_gather_into_tensor(gathered_ids, local_ids.contiguous())
    gathered_max = gathered_max.view(tp_size, batch_size)
    gathered_ids = gathered_ids.view(tp_size, batch_size)
    best_rank = torch.argmax(gathered_max, dim=0, keepdim=True)
    return torch.gather(gathered_ids, 0, best_rank).squeeze(0)


def _domino_tp_candidate_state(
    local_feedback_logits: torch.Tensor,
    *,
    candidate_pool_size: int,
    org_vocab_start: int,
    num_org: int,
    tp_group,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build one strict global candidate pool from vocab-sharded base logits."""
    num_steps, batch_size, local_vocab_size = local_feedback_logits.shape
    tp_size = int(tp_group.world_size)
    local_k = min(int(candidate_pool_size), int(local_vocab_size))
    if int(candidate_pool_size) > tp_size * local_k:
        raise ValueError("Domino TP shards do not cover the requested candidate pool.")

    pool_scores = local_feedback_logits.amax(dim=0)
    if num_org < local_vocab_size:
        pool_scores[:, num_org:].fill_(float("-inf"))
    local_scores, local_positions = torch.topk(
        pool_scores, k=local_k, dim=-1, sorted=False
    )
    local_ids = local_positions.to(torch.int64) + int(org_vocab_start)

    gathered_scores = torch.empty(
        (tp_size * batch_size, local_k),
        dtype=local_scores.dtype,
        device=local_scores.device,
    )
    gathered_ids = torch.empty(
        (tp_size * batch_size, local_k),
        dtype=torch.int64,
        device=local_scores.device,
    )
    tp_group.all_gather_into_tensor(gathered_scores, local_scores.contiguous())
    tp_group.all_gather_into_tensor(gathered_ids, local_ids.contiguous())
    gathered_scores = (
        gathered_scores.view(tp_size, batch_size, local_k)
        .permute(1, 0, 2)
        .reshape(batch_size, tp_size * local_k)
    )
    gathered_ids = (
        gathered_ids.view(tp_size, batch_size, local_k)
        .permute(1, 0, 2)
        .reshape(batch_size, tp_size * local_k)
    )
    global_positions = torch.topk(
        gathered_scores,
        k=int(candidate_pool_size),
        dim=-1,
        sorted=False,
    ).indices
    candidate_ids = torch.gather(gathered_ids, 1, global_positions).contiguous()

    owned = (candidate_ids >= int(org_vocab_start)) & (
        candidate_ids < int(org_vocab_start + num_org)
    )
    local_positions = (candidate_ids - int(org_vocab_start)).clamp(
        0, max(num_org - 1, 0)
    )
    candidate_base = torch.gather(
        local_feedback_logits.transpose(0, 1),
        2,
        local_positions[:, None, :].expand(-1, num_steps, -1),
    )
    # Each global candidate is owned by exactly one vocab shard, so SUM
    # reconstructs its base logit without gathering the full vocabulary.
    candidate_base.masked_fill_(~owned[:, None, :], 0)
    candidate_base = tp_group.all_reduce(candidate_base.contiguous())
    return candidate_ids, candidate_base.transpose(0, 1)


# Packed candidate pool (SGLANG_DFLASH_CORRECTOR_PACKED_POOL): each rank packs
# its shard's top-k ids with their per-slot logits and one all-gather replaces
# the two all-gathers and the all-reduce of ``_domino_tp_candidate_state``.
# Every input of the gate is the same on every rank, so all ranks take the
# same collectives. Rows (a shard, or ranks x per-rank candidates) stay below
# 32768 entries: the kernels' packed prefix sum counts ties in the upper 16
# bits of an int32.
_PACKED_POOL_MAX_ENTRIES = 32768
_packed_pool_state: dict = {}


def _packed_pool_kernels():
    from sglang.kernels.ops.speculative import dflash_dv2 as dflash

    return dflash


def _domino_packed_pool_decline(
    local: torch.Tensor, *, candidate_pool_size: int, world_size: int
) -> Optional[str]:
    """The first requirement of the packed pool kernels this block misses, or None."""
    shard = int(local.shape[-1])
    local_k = min(int(candidate_pool_size), shard)
    checks = (
        (local.is_cuda, "not on CUDA"),
        (local.dtype == torch.bfloat16, "head logits not BF16"),
        (local.is_contiguous(), "head logits not contiguous"),
        (local.shape[0] > 0, "empty batch"),
        (
            shard < _PACKED_POOL_MAX_ENTRIES,
            f"vocab shard {shard} not below {_PACKED_POOL_MAX_ENTRIES}",
        ),
        (
            int(candidate_pool_size)
            <= int(world_size) * local_k
            < _PACKED_POOL_MAX_ENTRIES,
            f"W x k = {world_size} x {local_k} outside "
            f"[{candidate_pool_size}, {_PACKED_POOL_MAX_ENTRIES})",
        ),
    )
    return next((reason for ok, reason in checks if not ok), None)


def _domino_packed_pool_applies(
    local: torch.Tensor, *, candidate_pool_size: int, world_size: int
) -> bool:
    reason = _domino_packed_pool_decline(
        local, candidate_pool_size=candidate_pool_size, world_size=world_size
    )
    if reason is not None and "declined" not in _packed_pool_state:
        _packed_pool_state["declined"] = True
        import logging

        logging.getLogger(__name__).warning(
            "SGLANG_DFLASH_CORRECTOR_PACKED_POOL is set but the packed pool "
            "DECLINED W=%d k=%d: %s; the candidate pool takes two all-gathers "
            "and an all-reduce",
            int(world_size),
            min(int(candidate_pool_size), int(local.shape[-1])),
            reason,
        )
    return reason is None


def _domino_tp_packed_candidate_state(
    local: torch.Tensor,
    *,
    first_slot: int,
    candidate_pool_size: int,
    org_vocab_start: int,
    num_org: int,
    tp_group,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_domino_tp_candidate_state`` from one all-gather.

    ``local`` [batch, slots, shard] are this rank's head logits; slots from
    ``first_slot`` on are corrected. Returns the same pool ids [batch, K], in
    the same order, and their base logits [batch, corrected, K], bit for bit:
    each rank sends its shard's top-k ids with their logits instead of
    reducing the logits of the gathered ids.
    """
    kernels = _packed_pool_kernels()
    world_size = int(tp_group.world_size)
    shard = int(local.shape[-1])
    local_k = min(int(candidate_pool_size), shard)
    packed = kernels.domino_pool_shard_select(
        local,
        first_slot=first_slot,
        num_org=int(num_org),
        vocab_start=int(org_vocab_start),
        k=local_k,
    )
    gathered = packed.new_empty((world_size,) + tuple(packed.shape))
    # A byte copy: the payload mixes ids and logit bits.
    tp_group.all_gather_into_tensor(
        gathered.view(-1).view(torch.uint8), packed.view(-1).view(torch.uint8)
    )
    if "logged" not in _packed_pool_state:
        _packed_pool_state["logged"] = True
        import logging

        logging.getLogger(__name__).info(
            "DFLASH corrector packed pool ENGAGED W=%d k=%d (pool=%d, "
            "corrected=%d, shard=%d, bytes_per_request=%d)",
            world_size,
            local_k,
            int(candidate_pool_size),
            int(local.shape[1]) - first_slot,
            shard,
            packed[0].numel() * packed.element_size(),
        )
    return kernels.domino_pool_merge(gathered, pool=int(candidate_pool_size))


def corrector_unary_scores(
    hidden: torch.Tensor,
    lm_head: nn.Module,
    *,
    tp_group,
    vocab_size: int,
    num_unary_slots: int,
    candidate_pool_size: int,
    in_cuda_graph: bool,
    packed_pool: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Score a block's draft slots, [batch, slots, hidden], on the vocab-sharded head.

    The first ``num_unary_slots`` slots stay uncorrected and return their exact
    argmax, [batch, num_unary_slots]. The others return their scores over one
    block-shared candidate pool, [batch, corrected slots, K], with the pool's
    token ids, [batch, K], or over the vocabulary with ids None. With
    ``packed_pool`` a vocab-sharded pool is built by one all-gather where the
    packed kernels apply (same pool, order and scores).
    """
    weight = lm_head.weight
    shard = getattr(lm_head, "shard_indices", None)
    if shard is not None:
        weight = weight[: shard.num_org_elements_padded]
    batch_size, num_slots = hidden.shape[:2]
    # As rows: matmul runs a strided 3-D input one request at a time, 1.3 ms
    # against 0.07 ms at batch 32 on B300.
    local = F.linear(hidden.reshape(batch_size * num_slots, -1), weight)
    local = local.view(batch_size, num_slots, -1)
    num_corrected = num_slots - num_unary_slots
    pool_size = min(candidate_pool_size, vocab_size)
    pooled = num_corrected > 0 and 0 < pool_size < vocab_size
    if (
        pooled
        and tp_group.world_size > 1
        and _domino_prefers_tp_candidate_pool(
            batch_size=batch_size,
            full_base_logits_bytes=num_slots
            * batch_size
            * vocab_size
            * local.element_size(),
            in_cuda_graph=in_cuda_graph,
        )
    ):
        shard_range = dict(
            org_vocab_start=shard.org_vocab_start_index,
            num_org=shard.num_org_elements,
            tp_group=tp_group,
        )
        unary_picks = [
            _domino_tp_first_ids(local[:, slot], **shard_range)
            for slot in range(num_unary_slots)
        ]
        if packed_pool and _domino_packed_pool_applies(
            local, candidate_pool_size=pool_size, world_size=tp_group.world_size
        ):
            candidate_ids, scores = _domino_tp_packed_candidate_state(
                local,
                first_slot=num_unary_slots,
                candidate_pool_size=pool_size,
                **shard_range,
            )
        else:
            candidate_ids, scores = _domino_tp_candidate_state(
                local[:, num_unary_slots:].transpose(0, 1),
                candidate_pool_size=pool_size,
                **shard_range,
            )
            scores = scores.transpose(0, 1)
        return (
            local.new_zeros((batch_size, 0), dtype=torch.int64)
            if not unary_picks
            else torch.stack(unary_picks, dim=1),
            scores,
            candidate_ids,
        )
    scores = tp_group.all_gather(local, dim=-1)[..., :vocab_size]
    unary_picks = scores[:, :num_unary_slots].argmax(dim=-1)
    scores = scores[:, num_unary_slots:]
    if not pooled:
        return unary_picks, scores, None
    candidate_ids = torch.topk(
        scores.amax(dim=1), k=pool_size, dim=-1, sorted=False
    ).indices
    scores = torch.gather(
        scores, 2, candidate_ids[:, None, :].expand(-1, num_corrected, -1)
    )
    return unary_picks, scores, candidate_ids


def validate_domino_runtime(
    *,
    device: torch.device,
    tp_size: int,
    tp_rank: int,
    target_vocab_size: int,
    draft_vocab_size: int,
    hidden_size: int,
    target_embedding: nn.Module,
    lm_head: nn.Module,
    prefix_gru: nn.GRU | None,
    embed_proj: nn.Sequential,
) -> None:
    """Validate the deliberately narrow correctness-first Domino runtime."""
    if device.type != "cuda":
        raise ValueError(f"DFLASH Domino currently requires CUDA, got {device}.")
    tp_size = int(tp_size)
    if tp_size < 1:
        raise ValueError(f"DFLASH Domino requires TP>=1, got TP={tp_size}.")
    tp_rank = int(tp_rank)
    if not 0 <= tp_rank < tp_size:
        raise ValueError(
            f"DFLASH Domino requires 0<=TP rank<TP size, got rank={tp_rank}, size={tp_size}."
        )
    if int(target_vocab_size) != int(draft_vocab_size):
        raise ValueError(
            "DFLASH Domino requires identical target and draft vocab sizes, "
            f"got target={target_vocab_size}, draft={draft_vocab_size}."
        )

    embedding_weight = getattr(target_embedding, "weight", None)
    lm_head_weight = getattr(lm_head, "weight", None)
    if embedding_weight is None or lm_head_weight is None:
        raise ValueError(
            "DFLASH Domino requires target embedding and lm_head weight tensors."
        )

    lm_head_shard = getattr(lm_head, "shard_indices", None)
    if lm_head_shard is not None:
        if (
            int(getattr(lm_head, "num_added_embeddings", 0)) != 0
            or int(lm_head_shard.num_added_elements) != 0
        ):
            raise ValueError(
                "DFLASH Domino does not support added-vocab lm_head shards."
            )
        if int(getattr(lm_head, "org_vocab_size", target_vocab_size)) != int(
            target_vocab_size
        ):
            raise ValueError(
                "DFLASH Domino lm_head original vocab size does not match the target."
            )
        if int(getattr(lm_head, "tp_size", tp_size)) != tp_size:
            raise ValueError(
                "DFLASH Domino lm_head TP size does not match the runtime TP size."
            )
        required_shard_fields = (
            "org_vocab_start_index",
            "org_vocab_end_index",
            "num_org_elements",
            "num_org_elements_padded",
        )
        missing_shard_fields = [
            name for name in required_shard_fields if not hasattr(lm_head_shard, name)
        ]
        if missing_shard_fields:
            raise ValueError(
                "DFLASH Domino lm_head shard metadata is missing: "
                + ", ".join(missing_shard_fields)
            )
        org_vocab_start = int(lm_head_shard.org_vocab_start_index)
        org_vocab_end = int(lm_head_shard.org_vocab_end_index)
        num_org = int(lm_head_shard.num_org_elements)
        num_org_padded = int(lm_head_shard.num_org_elements_padded)
        if (
            num_org <= 0
            or org_vocab_start < 0
            or org_vocab_end != org_vocab_start + num_org
            or org_vocab_end > int(target_vocab_size)
            or num_org_padded < num_org
        ):
            raise ValueError("DFLASH Domino lm_head original-vocab shard is invalid.")
        if int(lm_head_weight.shape[0]) < num_org_padded:
            raise ValueError(
                "DFLASH Domino lm_head weight is smaller than its padded vocab shard."
            )
        expected_start = tp_rank * num_org_padded
        expected_end = min(expected_start + num_org_padded, int(target_vocab_size))
        if (
            org_vocab_start != expected_start
            or org_vocab_end != expected_end
            or num_org != expected_end - expected_start
        ):
            raise ValueError(
                "DFLASH Domino lm_head vocab shard does not match its TP rank."
            )
    else:
        if tp_size != 1:
            raise ValueError("DFLASH Domino requires lm_head shard metadata for TP>1.")
        if int(lm_head_weight.shape[0]) != int(target_vocab_size):
            raise ValueError(
                "DFLASH Domino lm_head row count must equal the target vocab size, "
                f"got rows={int(lm_head_weight.shape[0])}, vocab={target_vocab_size}."
            )

    embedding_shard = getattr(target_embedding, "shard_indices", None)
    if embedding_shard is not None:
        if (
            int(getattr(target_embedding, "num_added_embeddings", 0)) != 0
            or int(embedding_shard.num_added_elements) != 0
        ):
            raise ValueError(
                "DFLASH Domino does not support added-vocab embedding shards."
            )
        if int(getattr(target_embedding, "org_vocab_size", target_vocab_size)) != int(
            target_vocab_size
        ):
            raise ValueError(
                "DFLASH Domino embedding original vocab size does not match the target."
            )
        embedding_tp_size = int(getattr(target_embedding, "tp_size", tp_size))
        if embedding_tp_size not in (1, tp_size):
            raise ValueError(
                "DFLASH Domino embedding TP size does not match the runtime TP size."
            )
        required_embedding_rows = (
            int(target_vocab_size)
            if embedding_tp_size == 1
            else int(embedding_shard.num_org_elements_padded)
        )
        if int(embedding_weight.shape[0]) < required_embedding_rows:
            raise ValueError(
                "DFLASH Domino embedding weight is smaller than its padded vocab shard."
            )
    elif int(embedding_weight.shape[0]) < int(target_vocab_size):
        if tp_size != 1:
            raise ValueError(
                "DFLASH Domino requires embedding shard metadata for TP>1."
            )
        raise ValueError(
            "DFLASH Domino target embedding has fewer rows than the target vocab "
            f"size: rows={int(embedding_weight.shape[0])}, vocab={target_vocab_size}."
        )

    if int(embedding_weight.shape[-1]) != int(hidden_size) or int(
        lm_head_weight.shape[-1]
    ) != int(hidden_size):
        raise ValueError(
            "DFLASH Domino target embedding/lm_head hidden size does not match "
            f"the draft hidden size {hidden_size}."
        )
    if prefix_gru is not None:
        if int(prefix_gru.input_size) != int(hidden_size):
            raise ValueError(
                "DFLASH Domino GRU input size does not match the draft hidden size."
            )
        if int(embed_proj[0].in_features) != int(hidden_size + prefix_gru.hidden_size):
            raise ValueError("DFLASH Domino projector input shape is inconsistent.")
    if int(embed_proj[2].out_features) != int(target_vocab_size):
        raise ValueError("DFLASH Domino projector output vocab size is inconsistent.")

    weights = (
        embedding_weight,
        lm_head_weight,
        embed_proj[0].weight,
        embed_proj[2].weight,
    )
    if prefix_gru is not None:
        weights += (prefix_gru.weight_ih_l0, prefix_gru.weight_hh_l0)
    non_bf16 = [
        str(weight.dtype) for weight in weights if weight.dtype != torch.bfloat16
    ]
    if non_bf16:
        raise ValueError(
            "DFLASH Domino currently requires BF16 target and projector weights; "
            f"found {non_bf16}."
        )


@torch.no_grad()
def domino_greedy_rollout(
    *,
    draft_hidden: torch.Tensor,
    bonus_tokens: torch.Tensor,
    target_embedding: nn.Module,
    lm_head_weight: torch.Tensor,
    prefix_gru: nn.GRU,
    embed_proj: nn.Sequential,
    vocab_size: int,
    shift_label: bool,
    candidate_pool_size: int,
    tp_group=None,
    lm_head_org_vocab_start: int = 0,
    lm_head_num_org: int | None = None,
    lm_head_num_org_padded: int | None = None,
    in_cuda_graph: bool,
) -> torch.Tensor:
    """Generate a Domino chain using one block-shared base-logit candidate pool."""
    if draft_hidden.ndim != 3:
        raise ValueError(
            f"draft_hidden must have shape [batch, block, hidden], got {tuple(draft_hidden.shape)}."
        )
    batch_size, block_size, hidden_size = draft_hidden.shape
    if bonus_tokens.shape != (batch_size,):
        raise ValueError(
            f"bonus_tokens must have shape ({batch_size},), got {tuple(bonus_tokens.shape)}."
        )

    num_proposals = int(block_size) - 1
    if num_proposals < 1:
        raise ValueError(f"Domino requires block_size > 1, got {block_size}.")
    candidate_pool_size = int(candidate_pool_size)
    if candidate_pool_size < 0:
        raise ValueError(
            "Domino candidate_pool_size must be non-negative, "
            f"got {candidate_pool_size}."
        )
    candidate_pool_size = min(candidate_pool_size, int(vocab_size))
    start = 0 if shift_label else 1
    z = draft_hidden[:, start : start + num_proposals, :]
    if int(z.shape[1]) != num_proposals:
        raise ValueError(
            "Domino draft hidden states do not contain enough proposal positions."
        )

    tp_size = int(tp_group.world_size) if tp_group is not None else 1
    if tp_size > 1 and (lm_head_num_org is None or lm_head_num_org_padded is None):
        raise ValueError(
            "Domino TP rollout requires local lm_head vocab shard metadata."
        )
    local_vocab_size = int(lm_head_num_org_padded) if tp_size > 1 else int(vocab_size)
    if tp_size > 1:
        num_org = int(lm_head_num_org)
        org_vocab_start = int(lm_head_org_vocab_start)
        if (
            num_org <= 0
            or num_org > local_vocab_size
            or org_vocab_start < 0
            or org_vocab_start + num_org > int(vocab_size)
        ):
            raise ValueError(
                "Domino TP rollout received an invalid lm_head vocab shard."
            )
    if int(lm_head_weight.shape[0]) < local_vocab_size:
        raise ValueError(
            "Domino lm_head weight is smaller than its padded vocab shard."
        )
    weight = lm_head_weight[:local_vocab_size]
    z_for_logits = z.to(weight.dtype) if z.dtype != weight.dtype else z
    logits_input = (
        z_for_logits.transpose(0, 1)
        .contiguous()
        .view(num_proposals * batch_size, hidden_size)
    )
    local_logits = F.linear(logits_input, weight).view(
        num_proposals, batch_size, local_vocab_size
    )
    use_tp_candidate_pool = (
        tp_size > 1
        and 0 < candidate_pool_size < int(vocab_size)
        and _domino_prefers_tp_candidate_pool(
            batch_size=batch_size,
            full_base_logits_bytes=num_proposals
            * batch_size
            * int(vocab_size)
            * local_logits.element_size(),
            in_cuda_graph=in_cuda_graph,
        )
    )
    first_ids = None
    candidate_ids = None
    candidate_base = None
    if tp_size == 1:
        base_logits = local_logits[:, :, : int(vocab_size)]
    elif use_tp_candidate_pool:
        first_ids = _domino_tp_first_ids(
            local_logits[0],
            org_vocab_start=int(lm_head_org_vocab_start),
            num_org=int(lm_head_num_org),
            tp_group=tp_group,
        )
        if num_proposals > 1:
            candidate_ids, candidate_base = _domino_tp_candidate_state(
                local_logits[1:],
                candidate_pool_size=candidate_pool_size,
                org_vocab_start=int(lm_head_org_vocab_start),
                num_org=int(lm_head_num_org),
                tp_group=tp_group,
            )
        base_logits = None
    else:
        local_logits_t = local_logits.view(
            num_proposals * batch_size, local_vocab_size
        ).T.contiguous()
        gathered_logits = torch.empty(
            (tp_size * local_vocab_size, num_proposals * batch_size),
            dtype=local_logits.dtype,
            device=local_logits.device,
        )
        tp_group.all_gather_into_tensor(gathered_logits, local_logits_t)
        base_logits = (
            gathered_logits.T[:, : int(vocab_size)]
            .contiguous()
            .view(num_proposals, batch_size, int(vocab_size))
        )

    if first_ids is None:
        first_ids = torch.argmax(base_logits[0], dim=-1).to(torch.long)
    proposals = [first_ids]
    if num_proposals == 1:
        return first_ids[:, None]

    candidate_weight = None
    if candidate_ids is not None:
        candidate_weight = F.embedding(candidate_ids, embed_proj[2].weight)
    elif 0 < candidate_pool_size < int(vocab_size):
        feedback_logits = base_logits[1:]
        candidate_ids = torch.topk(
            feedback_logits.amax(dim=0),
            k=candidate_pool_size,
            dim=-1,
            sorted=False,
        ).indices.contiguous()
        candidate_base = torch.gather(
            feedback_logits.transpose(0, 1),
            2,
            candidate_ids[:, None, :].expand(-1, num_proposals - 1, -1),
        ).transpose(0, 1)
        candidate_weight = F.embedding(candidate_ids, embed_proj[2].weight)

    prefix_ids = torch.stack((bonus_tokens, first_ids), dim=1)
    _, gru_hidden = prefix_gru(target_embedding(prefix_ids))

    for index in range(1, num_proposals):
        step_hidden = z[:, index, :]
        correction_hidden = embed_proj[1](
            embed_proj[0](torch.cat((step_hidden, gru_hidden[0]), dim=-1))
        )
        if candidate_ids is None:
            correction = embed_proj[2](correction_hidden)
            next_ids = torch.argmax(base_logits[index] + correction, dim=-1).to(
                torch.long
            )
        else:
            correction = torch.bmm(
                candidate_weight, correction_hidden.unsqueeze(-1)
            ).squeeze(-1)
            candidate_position = torch.argmax(
                candidate_base[index - 1] + correction, dim=-1
            )
            next_ids = torch.gather(
                candidate_ids, 1, candidate_position[:, None]
            ).squeeze(1)
        proposals.append(next_ids)
        if index + 1 < num_proposals:
            gru_hidden = _domino_gru_cell(
                prefix_gru, target_embedding(next_ids), gru_hidden[0]
            )[None]

    return torch.stack(proposals, dim=1)


# --- Domino transformer corrector (sgl-project/sglang#52165,
# python/sglang/srt/speculative/domino_corrector.py at 9d3f772692; kept in this
# module so it ships without a new file). Adapted to this tree: the kernels live
# in sglang.kernels.ops.speculative.dflash; the window keeps its own
# req_generation-keyed floors (CorrectorContext._record_floors) because this
# tree's DFlashDraftKVRing.record_floors keys them by rid; a PD decode window
# starts where DecodePreallocQueue._pre_alloc_fill_len says the KV ends. ---


def _rope_tables(positions: torch.Tensor, head_dim: int, dtype: torch.dtype):
    compute_dtype = torch.promote_types(dtype, torch.float32)
    dims = torch.arange(0, head_dim, 2, device=positions.device, dtype=compute_dtype)
    angles = positions[:, None] * (10000.0 ** (-dims / head_dim))
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def _rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


def _on_kernels(x: torch.Tensor) -> bool:
    """Whether the rollout's CUDA kernels take these activations: a CPU or a
    wider tensor runs the reference path, on any machine."""
    return x.is_cuda and x.dtype in (torch.bfloat16, torch.float32)


def _rms_norm(x: torch.Tensor, norm: nn.RMSNorm) -> torch.Tensor:
    """``weight * (x * rsqrt(mean(x^2) + eps))`` with FP32 statistics, rounded once."""
    if _on_kernels(x):
        from sglang.kernels.ops.layernorm.rmsnorm_fp32 import rmsnorm_fp32

        return rmsnorm_fp32(x, norm.weight, norm.eps)
    wide = x.to(torch.promote_types(x.dtype, torch.float32))
    wide = wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + norm.eps)
    return (wide * norm.weight).to(x.dtype)


def _fused_attention(x: torch.Tensor, head_dim: int) -> bool:
    """Whether the one-launch attention kernels serve these activations."""
    return _on_kernels(x) and head_dim >= 2 and head_dim & (head_dim - 1) == 0


def _history_attention(
    qkv: torch.Tensor, history: torch.Tensor, slot: int, heads: int
) -> torch.Tensor:
    """Attend a slot's two streams to the slots up to it, and record the slot.

    The contract is ``corrector_history_attention``'s; this is its reference.
    """
    bs, width = qkv.shape[0], qkv.shape[-1] // 3
    head_dim = width // heads
    if _fused_attention(qkv, head_dim):
        from sglang.kernels.ops.speculative.dflash_dv2 import (
            corrector_history_attention,
        )

        return corrector_history_attention(qkv, history, slot, heads=heads)
    # Both streams query the same history. Only the token stream contributes keys
    # and values, so a slot's draft hidden state never reaches later slots.
    history[:, :, slot] = qkv[:, 0, width:].view(bs, heads, 2 * head_dim)
    seen = history[:, :, : slot + 1]
    query = qkv[..., :width].unflatten(-1, (heads, head_dim))
    probs = torch.einsum("bshd,bhjd->bshj", query, seen[..., :head_dim]).softmax(-1)
    return torch.einsum("bshj,bhjd->bshd", probs, seen[..., head_dim:]).flatten(2)


def _context_attention(
    query: torch.Tensor,
    context_kv: torch.Tensor,
    valid: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    layer: int,
    heads: int,
) -> torch.Tensor:
    """Attend a slot's two streams to the window of projected target context.

    The contract is ``corrector_context_attention``'s; this is its reference.
    """
    head_dim = query.shape[-1] // heads
    if _fused_attention(query, head_dim):
        from sglang.kernels.ops.speculative.dflash_dv2 import (
            corrector_context_attention,
        )

        return corrector_context_attention(
            query, context_kv, valid, cos, sin, layer=layer, heads=heads
        )
    key, value = (
        context_kv[:, :, layer]
        .to(cos.dtype)
        .unflatten(-1, (2 * heads, head_dim))
        .chunk(2, dim=2)
    )
    key = _rotate(key, cos.repeat(1, 2)[:, None, :], sin.repeat(1, 2)[:, None, :])
    mask = valid.bool()[:, None, None, :]
    scores = torch.einsum(
        "bshd,bwhd->bshw", query.to(cos.dtype).unflatten(-1, (heads, head_dim)), key
    )
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    # A request without a window row attends to nothing.
    probs = scores.softmax(dim=-1) * mask.any(dim=-1, keepdim=True)
    return torch.einsum("bshw,bwhd->bshd", probs, value).flatten(2).to(query.dtype)


class CorrectorSampling(msgspec.Struct, frozen=True, kw_only=True):
    """How each request of a block draws its proposals."""

    # [batch], clamped above 0: a greedy row's temperature may be 0 and still divides.
    temperatures: torch.Tensor
    # [batch]; these rows take the argmax.
    greedy_mask: torch.Tensor
    # [batch, K] FP32 scratch, redrawn for every slot.
    noise: torch.Tensor


def _sampling_params(
    *, bs: int, sampling_info, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if sampling_info is None:
        return (
            torch.ones(bs, dtype=torch.float32, device=device),
            torch.ones(bs, dtype=torch.bool, device=device),
        )
    from sglang.srt.speculative.dspark_components.dspark_draft import (
        resolve_greedy_mask,
    )

    return (
        sampling_info.temperatures.view(-1)[:bs].float().clamp_min(1e-5),
        resolve_greedy_mask(bs=bs, sampling_info=sampling_info, device=device),
    )


# ``corrector_draw`` holds a request's whole pool in one program.
_FUSED_DRAW_MAX_POOL = 8192


def _draw(
    scores: torch.Tensor, candidate_ids: torch.Tensor, sampling: CorrectorSampling
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw [batch] tokens from q = softmax(scores / T) over the candidates, and
    return them with q, [batch, K].

    A greedy row takes its argmax and carries the point mass there, so one
    captured graph serves greedy and sampled rows. The contract is
    ``corrector_draw``'s; this is its reference.
    """
    noise = sampling.noise.exponential_()
    if (
        scores.is_cuda
        and scores.dtype == torch.float32
        and scores.shape[-1] <= _FUSED_DRAW_MAX_POOL
    ):
        from sglang.kernels.ops.speculative.dflash_dv2 import corrector_draw

        return corrector_draw(
            scores,
            noise,
            sampling.temperatures,
            sampling.greedy_mask.view(torch.uint8),
            candidate_ids,
        )
    q = (scores.float() / sampling.temperatures[:, None]).softmax(dim=-1)
    # Exponential race: argmax(q / E), E ~ Exp(1), is an exact draw from q.
    noise = noise.clamp_min(torch.finfo(torch.float32).tiny)
    greedy = sampling.greedy_mask[:, None]
    greedy_choice = scores.argmax(dim=-1, keepdim=True)
    choice = torch.where(
        greedy, greedy_choice, (q / noise).argmax(dim=-1, keepdim=True)
    )
    point_mass = torch.zeros_like(q).scatter_(1, greedy_choice, 1.0)
    return candidate_ids.gather(1, choice).squeeze(1), torch.where(
        greedy, point_mass, q
    )


class _CorrectorBlock(nn.Module):
    """One block's parameters; ``_RolloutPlan`` lays them out for the rollout."""

    def __init__(self, hidden_size: int, width: int, heads: int, eps: float):
        super().__init__()
        self.heads = heads
        self.self_norm = nn.RMSNorm(width, eps)
        self.self_qkv = nn.Linear(width, 3 * width, bias=False)
        self.self_out = nn.Linear(width, width, bias=False)
        self.cross_norm = nn.RMSNorm(width, eps)
        self.cross_q = nn.Linear(width, width, bias=False)
        self.cross_kv = nn.Linear(hidden_size, 2 * width, bias=False)
        self.cross_out = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.RMSNorm(width, eps)
        self.mlp_gate_up = nn.Linear(width, 8 * width, bias=False)
        self.mlp_down = nn.Linear(4 * width, width, bias=False)


class TransformerCorrector(nn.Module):
    """Two-stream Domino head conditioned on prior picks and committed context."""

    def __init__(self, hidden_size: int, config: dict, eps: float):
        super().__init__()
        width, heads = config["d_model"], config["heads"]
        self.head_dim = width // heads
        self.context_window = config["context_window"]
        self.input_hidden = nn.Linear(hidden_size, width, bias=False)
        self.input_token = nn.Linear(hidden_size, width, bias=False)
        self.blocks = nn.ModuleList(
            _CorrectorBlock(hidden_size, width, heads, eps)
            for _ in range(config["layers"])
        )
        self.output_norm = nn.RMSNorm(width, eps)
        from sglang.srt.layers.activation import SiluAndMul

        self.mlp_act = SiluAndMul()
        self._rollout_plans: dict = {}
        envs = _corrector_envs

        # Read once: the draft graphs capture whichever rollout this selects.
        self.batched_rollout = envs.SGLANG_DFLASH_CORRECTOR_BATCHED_ROLLOUT.get()
        self.first_slot_overlap = envs.SGLANG_DFLASH_CORRECTOR_FIRST_SLOT_OVERLAP.get()

    def project_context(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project committed target context to [..., layers, 2 * d_model]."""
        return torch.stack([block.cross_kv(hidden) for block in self.blocks], dim=-2)

    @torch.no_grad()
    def token_table(self, embedding: Callable, vocab_size: int) -> torch.Tensor:
        """[vocab, width]: what each token id adds to a slot's streams."""
        ids = torch.arange(vocab_size, device=self.input_token.weight.device)
        # Chunked: the embeddings of the whole vocabulary are tens of times the table.
        return torch.cat(
            [self.input_token(embedding(chunk)) for chunk in ids.split(8192)]
        )

    @torch.no_grad()
    def start_rollout(
        self,
        *,
        hidden: torch.Tensor,
        anchors: torch.Tensor,
        context_kv: torch.Tensor,
        context_mask: torch.Tensor,
        token_inputs: torch.Tensor,
        embed_proj: nn.Sequential,
        pool_size: int,
        in_cuda_graph: bool,
        single_kernel: Optional[str] = None,
    ) -> Optional["_BatchedRolloutStart"]:
        """Run the batched rollout's first slot before the candidate pool step,
        whose outputs it does not read (SGLANG_DFLASH_CORRECTOR_FIRST_SLOT_OVERLAP),
        or return None. ``pool_size`` is the pool that step returns, 0 for none.
        ``single_kernel`` names the single-kernel rollout that takes this block
        (CorrectorDraftSampler), which runs no batched first slot: then None.
        Hand the result to ``propose`` of the same block, which joins it."""
        if self.first_slot_overlap == CorrectorFirstSlotOverlap.OFF:
            return None
        if single_kernel is not None:
            _first_slot_overlap_log_once(
                "single_kernel",
                "DFLASH corrector first slot overlap declined: the single-kernel %s "
                "rollout takes the block (it starts no batched first slot)",
                single_kernel,
            )
            return None
        plan = self._rollout_plan(hidden.shape[1])
        reason = _first_slot_overlap_decline(
            self,
            plan,
            hidden=hidden,
            context_kv=context_kv,
            token_inputs=token_inputs,
            embed_proj=embed_proj,
            pool_size=pool_size,
        )
        if reason is not None:
            _first_slot_overlap_log_once(
                "declined",
                "SGLANG_DFLASH_CORRECTOR_FIRST_SLOT_OVERLAP=%s is set but the "
                "corrector's first slot runs after the candidate pool step: %s",
                self.first_slot_overlap,
                reason,
                warning=True,
            )
            return None
        side = None
        if self.first_slot_overlap == CorrectorFirstSlotOverlap.STREAM and in_cuda_graph:
            side = _first_slot_side_stream(hidden.device)
        _first_slot_overlap_log_once(
            "stream" if side is not None else "serial",
            "DFLASH corrector first slot overlap ENGAGED (mode=%s, layers=%d): the "
            "first slot's layers run %s",
            "STREAM" if side is not None else "SERIAL",
            len(plan.blocks),
            "on a side stream beside the candidate pool step"
            if side is not None
            else "before the candidate pool step",
        )
        return _batched_rollout_start(
            self,
            plan,
            hidden=hidden,
            anchors=anchors,
            context_kv=context_kv,
            context_mask=context_mask,
            token_inputs=token_inputs,
            embed_proj=embed_proj,
            side=side,
        )

    def _rollout_plan(self, num_slots: int) -> "_RolloutPlan":
        weight = self.input_token.weight
        key = (num_slots, weight.device, weight.dtype)
        if key not in self._rollout_plans:
            self._rollout_plans[key] = _RolloutPlan.build(self, num_slots)
        return self._rollout_plans[key]

    @torch.no_grad()
    def propose(
        self,
        *,
        hidden: torch.Tensor,
        anchors: torch.Tensor,
        context_kv: torch.Tensor,
        context_mask: torch.Tensor,
        token_inputs: torch.Tensor,
        embed_proj: nn.Sequential,
        unary_picks: torch.Tensor,
        unary_scores: torch.Tensor,
        candidate_ids: Optional[torch.Tensor] = None,
        sampling: Optional[CorrectorSampling] = None,
        first_slot: Optional["_BatchedRolloutStart"] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Propose [batch, slots] tokens. Slot 1 follows the anchor.

        The first ``unary_picks.shape[1]`` slots keep those picks. The others add
        the correction to ``unary_scores``, which span ``candidate_ids`` or the
        vocabulary (see ``corrector_unary_scores``), and take the argmax. With
        ``sampling``, which needs ``candidate_ids``, they draw from the corrected
        scores instead and their q, [batch, corrected slots, K], is returned too.

        ``token_inputs`` is ``token_table``'s [vocab, width] table.

        A block is a few hundred small kernels, so the rollout is laid out for few
        launches (see ``_RolloutPlan``). In the blocks, as in training, products
        round in the activation dtype and norms accumulate in FP32. The output head
        runs in FP32: its sums are the scores the picks are compared on.
        """
        bs, num_slots, hidden_size = hidden.shape
        num_unary_slots = unary_picks.shape[1]
        plan = self._rollout_plan(num_slots)
        if first_slot is not None:
            _batched_rollout_join(first_slot)
        if _batched_rollout_applies(
            self,
            plan,
            hidden=hidden,
            context_kv=context_kv,
            token_inputs=token_inputs,
            embed_proj=embed_proj,
            candidate_ids=candidate_ids,
        ):
            return _batched_rollout(
                self,
                plan,
                hidden=hidden,
                anchors=anchors,
                context_kv=context_kv,
                context_mask=context_mask,
                token_inputs=token_inputs,
                embed_proj=embed_proj,
                unary_picks=unary_picks,
                unary_scores=unary_scores,
                candidate_ids=candidate_ids,
                sampling=sampling,
                start=first_slot,
            )
        if first_slot is not None:
            _first_slot_overlap_log_once(
                "unused",
                "DFLASH corrector first slot started early, but the batched rollout "
                "declined this block; the per-slot rollout recomputes it",
                warning=True,
            )
        wide, width, head_dim = plan.wide, plan.width, self.head_dim
        heads = width // head_dim

        # The correction's first layer, split into its draft hidden and state inputs.
        head_weight = embed_proj[0].weight.to(wide)
        hidden_part = F.linear(hidden.to(wide), head_weight[:, :hidden_size])
        state_t = head_weight[:, hidden_size:].T
        if candidate_ids is not None:
            # [batch, K, emb_dim]: the output rows of the pool, shared by the block.
            candidate_weight = F.embedding(candidate_ids, embed_proj[2].weight).to(wide)
            unary_scores = unary_scores.to(wide)

        context_valid = context_mask.to(torch.uint8)
        # [batch, slots, 2 streams, width]: what each stream adds to the token.
        hidden_query = self.input_hidden(hidden)
        slot_inputs = torch.stack((torch.zeros_like(hidden_query), hidden_query), dim=2)
        # [batch, heads, slots, 2 * head_dim]: a slot's key, then its value.
        history = [
            hidden_query.new_empty((bs, heads, num_slots, 2 * head_dim))
            for _ in plan.blocks
        ]
        previous = anchors
        picks, q_rows = [], []
        for i in range(num_slots):
            streams = token_inputs[previous][:, None, :] + slot_inputs[:, i]
            flat = streams.view(bs * 2, width)
            for j, (block, norms) in enumerate(zip(plan.blocks, self.blocks)):
                inputs = _rms_norm(streams, norms.self_norm)
                attended = _history_attention(
                    torch.matmul(inputs, block.query_key_value_t[i]),
                    history[j],
                    i,
                    heads,
                )
                flat.addmm_(attended.reshape(bs * 2, width), block.self_out_t)

                inputs = _rms_norm(streams, norms.cross_norm)
                attended = _context_attention(
                    torch.matmul(inputs, block.cross_query_t[i]),
                    context_kv,
                    context_valid,
                    plan.context_cos,
                    plan.context_sin,
                    layer=j,
                    heads=heads,
                )
                flat.addmm_(attended.reshape(bs * 2, width), block.cross_out_t)

                inputs = _rms_norm(streams, norms.mlp_norm)
                gate_up = torch.matmul(inputs, block.gate_up_t)
                # The fused op picks its backend by machine, not by tensor.
                hidden_mlp = (
                    self.mlp_act(gate_up)
                    if _on_kernels(gate_up)
                    else self.mlp_act.forward_native(gate_up)
                )
                flat.addmm_(hidden_mlp.view(bs * 2, -1), block.down_t)
            if i < num_unary_slots:
                previous = unary_picks[:, i]
            else:
                state = _rms_norm(streams[:, 1].to(wide), self.output_norm)
                correction = embed_proj[1](
                    torch.addmm(hidden_part[:, i], state, state_t)
                )
                scores = unary_scores[:, i - num_unary_slots]
                if candidate_ids is None:
                    previous = (
                        scores + embed_proj[2](correction.to(scores.dtype))
                    ).argmax(dim=-1)
                else:
                    scores = torch.baddbmm(
                        scores[:, :, None], candidate_weight, correction[:, :, None]
                    )[:, :, 0]
                    if sampling is None:
                        choice = scores.argmax(dim=-1, keepdim=True)
                        previous = candidate_ids.gather(1, choice).squeeze(1)
                    else:
                        previous, q = _draw(scores, candidate_ids, sampling)
                        q_rows.append(q)
            picks.append(previous)
        return torch.stack(picks, dim=1), torch.stack(q_rows, dim=1) if q_rows else None


class _BlockPlan(msgspec.Struct, frozen=True, kw_only=True):
    """One block's weights as the rollout multiplies them, input-major.

    A leading [slots] axis holds a slot's rotation.
    """

    # [slots, width, 3 * width]: the query columns, then each head's key columns
    # and its value columns.
    query_key_value_t: torch.Tensor
    self_out_t: torch.Tensor  # [width, width]
    cross_query_t: torch.Tensor  # [slots, width, width]
    cross_out_t: torch.Tensor  # [width, width]
    gate_up_t: torch.Tensor  # [width, 8 * width]
    down_t: torch.Tensor  # [4 * width, width]


class _RolloutPlan(msgspec.Struct, frozen=True, kw_only=True):
    """A corrector's weights rearranged so a rollout step is few kernel launches.

    A slot's rotation and the attention scale move into the query and key rows,
    and every weight is stored input-major.
    """

    wide: torch.dtype  # what the output head runs in, and the plan is derived in
    width: int
    # [window, head_dim / 2], wide: the rotation of each window row, oldest first,
    # pairing dimension d with d + head_dim / 2.
    context_cos: torch.Tensor
    context_sin: torch.Tensor
    blocks: tuple[_BlockPlan, ...]

    @classmethod
    def build(cls, corrector: "TransformerCorrector", num_slots: int) -> "_RolloutPlan":
        token_weight = corrector.input_token.weight
        dtype = token_weight.dtype
        wide = torch.promote_types(dtype, torch.float32)
        width, head_dim = token_weight.shape[0], corrector.head_dim
        heads = width // head_dim
        positions = torch.arange(1, num_slots + 1, device=token_weight.device)
        cos, sin = _rope_tables(positions, head_dim, wide)
        offsets = torch.arange(-corrector.context_window, 0, device=token_weight.device)
        context_cos, context_sin = _rope_tables(offsets, head_dim, wide)

        def rotated(weight):
            # [slots, width, in]: each head's block of output rows, rotated per slot.
            rows = weight.unflatten(0, (heads, head_dim)).transpose(1, 2)
            rows = _rotate(rows[None], cos[:, None, None, :], sin[:, None, None, :])
            return rows.transpose(2, 3).flatten(1, 2)

        def input_major(weight):
            return weight.mT.to(dtype).contiguous()

        blocks = []
        for block in corrector.blocks:
            query, key, value = block.self_qkv.weight.to(wide).chunk(3, dim=0)
            scale = head_dim**-0.5
            blocks.append(
                _BlockPlan(
                    query_key_value_t=input_major(
                        torch.cat(
                            (
                                rotated(query) * scale,
                                torch.stack(
                                    (
                                        rotated(key).unflatten(1, (heads, head_dim)),
                                        value.unflatten(0, (heads, head_dim)).expand(
                                            num_slots, -1, -1, -1
                                        ),
                                    ),
                                    dim=2,
                                ).flatten(1, 3),
                            ),
                            dim=1,
                        )
                    ),
                    self_out_t=input_major(block.self_out.weight),
                    cross_query_t=input_major(
                        rotated(block.cross_q.weight.to(wide)) * scale
                    ),
                    cross_out_t=input_major(block.cross_out.weight),
                    gate_up_t=input_major(block.mlp_gate_up.weight),
                    down_t=input_major(block.mlp_down.weight),
                )
            )
        return cls(
            wide=wide,
            width=width,
            context_cos=context_cos[:, : head_dim // 2].contiguous(),
            context_sin=context_sin[:, : head_dim // 2].contiguous(),
            blocks=tuple(blocks),
        )


# --- Batched rollout: every request of a block advances one phase per launch
# (sglang.kernels.ops.speculative.dflash, "Batched corrector rollout"), 14
# launches per slot at two layers against about 45. Opt-in. ---

# Each projection's weights are spread over column blocks of at most 32 KB per
# program; pdl lets a launch start while the previous one finishes;
# head_chunks None picks by batch size. Measured on VR200 (one GPU, d_model
# 256, pool 2048, K 4/5/7, batch 1-128).
_BATCHED_ROLLOUT_TUNING = {
    "pdl": True,
    "context_warps": 8,
    "block_m": 16,
    "block_n": 64,
    "mlp_block_n": 32,
    "down_block_n": 16,
    "head_chunks": None,
}
# One program holds a request's window for the context attention, and its pool
# for the draw.
_BATCHED_ROLLOUT_MAX_WINDOW = 256
_BATCHED_ROLLOUT_HEAD_BLOCK = 32
_batched_rollout_state: dict = {}


def _batched_rollout_kernels():
    from sglang.kernels.ops.speculative import dflash_dv2 as dflash

    return dflash


def _power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def _batched_rollout_applies(
    corrector: "TransformerCorrector",
    plan: "_RolloutPlan",
    *,
    hidden: torch.Tensor,
    context_kv: torch.Tensor,
    token_inputs: torch.Tensor,
    embed_proj: nn.Sequential,
    candidate_ids: Optional[torch.Tensor],
) -> bool:
    """Whether the batched kernels take this block: opted in, on CUDA, BF16, a
    candidate pool, and shapes the kernels hold in one program. An opted-in
    block they decline is logged once with the reason."""
    if not corrector.batched_rollout:
        return False
    reason = _batched_rollout_decline(
        corrector,
        plan,
        hidden=hidden,
        context_kv=context_kv,
        token_inputs=token_inputs,
        embed_proj=embed_proj,
        candidate_ids=candidate_ids,
    )
    if reason is not None and "declined" not in _batched_rollout_state:
        _batched_rollout_state["declined"] = True
        import logging

        logging.getLogger(__name__).warning(
            "SGLANG_DFLASH_CORRECTOR_BATCHED_ROLLOUT is set but the per-slot "
            "corrector rollout runs: %s",
            reason,
        )
    return reason is None


def _batched_rollout_decline(
    corrector: "TransformerCorrector",
    plan: "_RolloutPlan",
    *,
    hidden: torch.Tensor,
    context_kv: torch.Tensor,
    token_inputs: torch.Tensor,
    embed_proj: nn.Sequential,
    candidate_ids: Optional[torch.Tensor],
) -> Optional[str]:
    """The first requirement of the batched kernels this block misses, or None."""
    width, head_dim = plan.width, corrector.head_dim
    emb_dim = embed_proj[0].weight.shape[0]
    inter = plan.blocks[0].down_t.shape[0]
    checks = (
        (candidate_ids is not None, "no candidate pool"),
        (hidden.is_cuda, "not on CUDA"),
        (hidden.shape[0] > 0, "empty batch"),
        (
            hidden.dtype == token_inputs.dtype == context_kv.dtype == torch.bfloat16
            and plan.blocks[0].self_out_t.dtype == torch.bfloat16,
            "activations, token table, window or weights not BF16",
        ),
        (
            context_kv.is_contiguous()
            and token_inputs.is_contiguous()
            and embed_proj[2].weight.is_contiguous(),
            "window, token table or output projection not contiguous",
        ),
        (context_kv.shape[1] <= _BATCHED_ROLLOUT_MAX_WINDOW, "window above 256"),
        (
            candidate_ids is not None
            and candidate_ids.dtype == torch.int64
            and 0 < candidate_ids.shape[1] <= 8192
            and candidate_ids.shape[1] % _BATCHED_ROLLOUT_HEAD_BLOCK == 0,
            "pool not int64, above 8192 or not a multiple of 32",
        ),
        (
            isinstance(embed_proj[1], nn.SiLU)
            and embed_proj[0].bias is None
            and embed_proj[2].bias is None,
            "projector not Linear-SiLU-Linear without bias",
        ),
        (
            all(_power_of_two(v) for v in (width, head_dim, inter, emb_dim))
            and width >= 64
            and head_dim >= 16
            and emb_dim >= 32
            and inter >= 64,
            f"shapes width={width} head_dim={head_dim} inter={inter} emb={emb_dim}",
        ),
    )
    return next((reason for ok, reason in checks if not ok), None)


def _batched_rollout_head_chunks(bs: int, pool: int, device: torch.device) -> int:
    """Programs per request for the output head."""
    chunks = _BATCHED_ROLLOUT_TUNING["head_chunks"]
    if chunks is None and device.type != "cuda":
        chunks = 1
    if chunks is None:
        # Measured on VR200 at pool 2048: 16 is best at batch <= 8 and >= 128,
        # 8 in between (within 1-5% of 16 there).
        chunks = 16 if bs <= 8 or bs >= 128 else 8
    while chunks > 1 and pool % (chunks * _BATCHED_ROLLOUT_HEAD_BLOCK):
        chunks //= 2
    return chunks


def _batched_rollout_noise(
    sampling: Optional[CorrectorSampling], *, slots: int, bs: int, pool: int
) -> Optional[torch.Tensor]:
    """Each corrected slot's Exp(1) draws, [slots, batch, pool]: the same
    generator calls, in the same order and sizes, as ``_draw`` makes per slot.
    On CUDA they run on a side stream beside the first slot's layers."""
    if sampling is None:
        return None
    noise = sampling.noise.new_empty((slots, bs, pool))
    if not noise.is_cuda:
        for slot in range(slots):
            noise[slot].exponential_()
        return noise
    key = ("side_stream", noise.device)
    if key not in _batched_rollout_state:
        _batched_rollout_state[key] = torch.cuda.Stream(device=noise.device)
    side = _batched_rollout_state[key]
    side.wait_stream(torch.cuda.current_stream(noise.device))
    with torch.cuda.stream(side):
        for slot in range(slots):
            noise[slot].exponential_()
    # The current stream joins the side stream before its first read of
    # ``noise``, so the allocator's stream for it stays the current one.
    return noise


def _batched_rollout_log_once(**fields) -> None:
    if "logged" in _batched_rollout_state:
        return
    _batched_rollout_state["logged"] = True
    import logging

    logging.getLogger(__name__).info(
        "DFLASH corrector batched rollout engaged (%s)",
        ", ".join(f"{k}={v}" for k, v in fields.items()),
    )


def _batched_rollout(
    corrector: "TransformerCorrector",
    plan: "_RolloutPlan",
    *,
    hidden: torch.Tensor,
    anchors: torch.Tensor,
    context_kv: torch.Tensor,
    context_mask: torch.Tensor,
    token_inputs: torch.Tensor,
    embed_proj: nn.Sequential,
    unary_picks: torch.Tensor,
    unary_scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    sampling: Optional[CorrectorSampling],
    start: Optional["_BatchedRolloutStart"] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``TransformerCorrector.propose`` over a candidate pool, one launch per
    phase of a slot for the whole batch. ``start`` is the block's
    ``_batched_rollout_start``, already joined, when its first slot ran early."""
    kernels = _batched_rollout_kernels()
    tuning = _BATCHED_ROLLOUT_TUNING
    bs, num_slots, _ = hidden.shape
    num_unary_slots = unary_picks.shape[1]
    corrected = num_slots - num_unary_slots
    pool = candidate_ids.shape[1]
    chunks = _batched_rollout_head_chunks(bs, pool, hidden.device)
    _batched_rollout_log_once(
        layers=len(plan.blocks),
        d_model=plan.width,
        slots=num_slots,
        pool=pool,
        sampled=sampling is not None,
        head_chunks=chunks,
        pdl=tuning["pdl"],
    )

    if start is None:
        start = _batched_rollout_prologue(
            corrector, plan, hidden=hidden, context_mask=context_mask, embed_proj=embed_proj
        )
    head_weight = embed_proj[0].weight
    hidden_part, correction = start.hidden_part, start.correction
    unary = unary_scores.contiguous()
    pool_ids = candidate_ids.contiguous()

    noise = _batched_rollout_noise(sampling, slots=corrected, bs=bs, pool=pool)
    temperatures = greedy = None
    if sampling is not None:
        temperatures = sampling.temperatures.contiguous()
        greedy = sampling.greedy_mask.contiguous().view(torch.uint8)

    launch = _batched_rollout_launch(tuning)
    buffers = start.buffers
    picks = pool_ids.new_empty((bs, num_slots))
    if num_unary_slots:
        picks[:, :num_unary_slots].copy_(unary_picks)
    scores = torch.empty((bs, pool), dtype=plan.wide, device=hidden.device)
    counts = torch.zeros((bs,), dtype=torch.int32, device=hidden.device)
    q = (
        # q is FP32 whatever the head's dtype, as _draw computes it.
        torch.empty((bs, corrected, pool), dtype=torch.float32, device=hidden.device)
        if sampling is not None
        else None
    )

    for i in range(num_slots):
        if i > 0 or not start.first_slot_done:
            _batched_rollout_slot_layers(
                kernels,
                start,
                plan=plan,
                corrector=corrector,
                token_inputs=token_inputs,
                context_kv=context_kv,
                previous=anchors if i == 0 else picks[:, i - 1],
                slot=i,
            )
        if i < num_unary_slots:
            continue
        if i == num_unary_slots and noise is not None and noise.is_cuda:
            torch.cuda.current_stream(noise.device).wait_stream(
                _batched_rollout_state[("side_stream", noise.device)]
            )
        kernels.corrector_rollout_correction(
            streams=buffers.streams,
            norm_weight=corrector.output_norm.weight,
            eps=corrector.output_norm.eps,
            hidden_part=hidden_part,
            head_weight=head_weight,
            correction=correction,
            slot=i,
            pdl=launch["pdl"],
        )
        kernels.corrector_rollout_head(
            streams=buffers.streams,
            norm_weight=corrector.output_norm.weight,
            eps=corrector.output_norm.eps,
            hidden_part=hidden_part,
            head_weight=head_weight,
            out_weight=embed_proj[2].weight,
            candidate_ids=pool_ids,
            unary_scores=unary,
            noise=None if noise is None else noise[i - num_unary_slots],
            temperatures=temperatures,
            greedy_mask=greedy,
            scores=scores,
            counts=counts,
            picks=picks,
            q=q,
            slot=i,
            chunks=chunks,
            block_c=_BATCHED_ROLLOUT_HEAD_BLOCK,
            correction=correction,
            pdl=launch["pdl"],
        )
    return picks, q


class _BatchedRolloutStart(msgspec.Struct, frozen=True, kw_only=True):
    """A block's batched rollout inputs and buffers, the rollout's first slot
    done when it started ahead of the candidate pool step, and the side stream
    it ran on, which the caller's stream joins before the rest."""

    hidden_part: torch.Tensor  # [batch, slots, emb], wide
    hidden_query: torch.Tensor  # [batch, slots, width]
    valid: torch.Tensor  # [batch, window] uint8
    buffers: SimpleNamespace
    correction: torch.Tensor  # [batch, emb], wide
    history: tuple  # per layer [batch, heads, slots, 2 * head_dim]
    first_slot_done: bool = False
    side_stream: Any = None


def _batched_rollout_launch(tuning: dict) -> dict:
    return dict(block_m=tuning["block_m"], pdl=bool(tuning["pdl"]))


def _batched_rollout_prologue(
    corrector: "TransformerCorrector",
    plan: "_RolloutPlan",
    *,
    hidden: torch.Tensor,
    context_mask: torch.Tensor,
    embed_proj: nn.Sequential,
) -> _BatchedRolloutStart:
    """The block's inputs, as the per-slot rollout computes them, and the
    rollout's buffers. None of it reads the candidate pool."""
    bs, num_slots, hidden_size = hidden.shape
    width, heads = plan.width, plan.width // corrector.head_dim
    inter = plan.blocks[0].down_t.shape[0]
    head_weight = embed_proj[0].weight
    hidden_part = F.linear(
        hidden.to(plan.wide), head_weight.to(plan.wide)[:, :hidden_size]
    ).contiguous()
    hidden_query = corrector.input_hidden(hidden).contiguous()
    valid = context_mask.to(torch.uint8).contiguous()

    def activations(*shape):
        return hidden_query.new_empty(shape)

    # [batch, 2 streams, width]: a layer's input and output, and its state after
    # the self attention and after the cross attention.
    buffers = SimpleNamespace(
        streams=activations(bs, 2, width),
        after_self=activations(bs, 2, width),
        after_cross=activations(bs, 2, width),
        attn=activations(bs, 2, width),
        context_out=activations(bs, 2, width),
        mlp_hidden=activations(bs, 2, inter),
    )
    correction = torch.empty(
        (bs, head_weight.shape[0]), dtype=plan.wide, device=hidden.device
    )
    history = tuple(
        activations(bs, heads, num_slots, 2 * corrector.head_dim) for _ in plan.blocks
    )
    return _BatchedRolloutStart(
        hidden_part=hidden_part,
        hidden_query=hidden_query,
        valid=valid,
        buffers=buffers,
        correction=correction,
        history=history,
    )


def _batched_rollout_slot_layers(
    kernels,
    start: _BatchedRolloutStart,
    *,
    plan: "_RolloutPlan",
    corrector: "TransformerCorrector",
    token_inputs: torch.Tensor,
    context_kv: torch.Tensor,
    previous: torch.Tensor,
    slot: int,
) -> None:
    """Every layer of one slot: its streams start from ``previous``'s token."""
    tuning = _BATCHED_ROLLOUT_TUNING
    launch = _batched_rollout_launch(tuning)
    heads = plan.width // corrector.head_dim
    for j, (block, norms) in enumerate(zip(plan.blocks, corrector.blocks)):
        kernels.corrector_rollout_self_attention(
            streams=start.buffers.streams,
            token_table=token_inputs,
            previous=previous if j == 0 else None,
            hidden_query=start.hidden_query,
            norm_weight=norms.self_norm.weight,
            eps=norms.self_norm.eps,
            qkv=block.query_key_value_t[slot],
            history=start.history[j],
            attn=start.buffers.attn,
            slot=slot,
            heads=heads,
            **launch,
        )
        _batched_rollout_layer(
            kernels,
            start.buffers,
            plan=plan,
            block=block,
            norms=norms,
            slot=slot,
            layer=j,
            heads=heads,
            context=context_kv,
            valid=start.valid,
            tuning=tuning,
            launch=launch,
        )


def _batched_rollout_start(
    corrector: "TransformerCorrector",
    plan: "_RolloutPlan",
    *,
    hidden: torch.Tensor,
    anchors: torch.Tensor,
    context_kv: torch.Tensor,
    context_mask: torch.Tensor,
    token_inputs: torch.Tensor,
    embed_proj: nn.Sequential,
    side,
) -> _BatchedRolloutStart:
    """The prologue and the first slot's layers, on ``side`` when given (it
    first waits for the current stream), else on the current stream."""
    if side is not None:
        side.wait_stream(_current_stream(hidden.device))
    with _on_stream(side) if side is not None else nullcontext():
        start = _batched_rollout_prologue(
            corrector, plan, hidden=hidden, context_mask=context_mask, embed_proj=embed_proj
        )
        _batched_rollout_slot_layers(
            _batched_rollout_kernels(),
            start,
            plan=plan,
            corrector=corrector,
            token_inputs=token_inputs,
            context_kv=context_kv,
            previous=anchors,
            slot=0,
        )
    return msgspec.structs.replace(start, first_slot_done=True, side_stream=side)


def _batched_rollout_join(start: _BatchedRolloutStart) -> None:
    """The current stream waits for the side stream's first slot. Its tensors
    were allocated on the side stream, which only this fork uses and which waits
    for the current stream before each use, so their blocks are not reused early."""
    if start.side_stream is not None:
        _current_stream(start.hidden_part.device).wait_stream(start.side_stream)


def _current_stream(device: torch.device):
    return torch.cuda.current_stream(device)


def _on_stream(stream):
    return torch.cuda.stream(stream)


def _first_slot_side_stream(device: torch.device):
    key = ("first_slot_stream", device)
    if key not in _batched_rollout_state:
        _batched_rollout_state[key] = torch.cuda.Stream(device=device)
    return _batched_rollout_state[key]


def _first_slot_overlap_decline(
    corrector: "TransformerCorrector",
    plan: "_RolloutPlan",
    *,
    hidden: torch.Tensor,
    context_kv: torch.Tensor,
    token_inputs: torch.Tensor,
    embed_proj: nn.Sequential,
    pool_size: int,
) -> Optional[str]:
    """Why the first slot cannot start ahead of the pool step, or None: the
    batched rollout must take the block whatever pool the step returns."""
    if corrector.first_slot_overlap not in (
        CorrectorFirstSlotOverlap.SERIAL,
        CorrectorFirstSlotOverlap.STREAM,
    ):
        return f"value {corrector.first_slot_overlap} is not 0, 1 or 2"
    if not corrector.batched_rollout:
        return "SGLANG_DFLASH_CORRECTOR_BATCHED_ROLLOUT is off"
    # The pool step returns int64 ids [batch, pool_size]; the gate reads only that.
    candidate_ids = (
        torch.empty((hidden.shape[0], pool_size), dtype=torch.int64, device="meta")
        if pool_size > 0
        else None
    )
    return _batched_rollout_decline(
        corrector,
        plan,
        hidden=hidden,
        context_kv=context_kv,
        token_inputs=token_inputs,
        embed_proj=embed_proj,
        candidate_ids=candidate_ids,
    )


def _first_slot_overlap_log_once(key: str, message: str, *args, warning: bool = False) -> None:
    state_key = ("first_slot_logged", key)
    if state_key in _batched_rollout_state:
        return
    _batched_rollout_state[state_key] = True
    import logging

    logger = logging.getLogger(__name__)
    (logger.warning if warning else logger.info)(message, *args)


def _batched_rollout_layer(
    kernels, buffers, *, plan, block, norms, slot, layer, heads, context, valid, tuning, launch
) -> None:
    """A layer after its self attention, five launches over column blocks:
    self output; cross query and context attention; cross output; MLP up; down."""
    kernels.corrector_rollout_linear_residual(
        input=buffers.attn,
        residual=buffers.streams,
        weight=block.self_out_t,
        out=buffers.after_self,
        block_n=tuning["block_n"],
        **launch,
    )
    kernels.corrector_rollout_cross_context(
        streams=buffers.after_self,
        norm_weight=norms.cross_norm.weight,
        eps=norms.cross_norm.eps,
        cross_query=block.cross_query_t[slot],
        context=context,
        valid=valid,
        cos=plan.context_cos,
        sin=plan.context_sin,
        out=buffers.context_out,
        layer=layer,
        heads=heads,
        pdl=launch["pdl"],
        num_warps=tuning["context_warps"],
    )
    kernels.corrector_rollout_linear_residual(
        input=buffers.context_out,
        residual=buffers.after_self,
        weight=block.cross_out_t,
        out=buffers.after_cross,
        block_n=tuning["block_n"],
        **launch,
    )
    kernels.corrector_rollout_mlp_up(
        streams=buffers.after_cross,
        norm_weight=norms.mlp_norm.weight,
        eps=norms.mlp_norm.eps,
        gate_up=block.gate_up_t,
        hidden=buffers.mlp_hidden,
        block_n=tuning["mlp_block_n"],
        **launch,
    )
    kernels.corrector_rollout_linear_residual(
        input=buffers.mlp_hidden,
        residual=buffers.after_cross,
        weight=block.down_t,
        out=buffers.streams,
        block_n=tuning["down_block_n"],
        **launch,
    )


def _decode_window_start(req) -> int:
    """The first position a PD decode server computes for ``req``: the KV the
    transfer delivered ends there (DecodePreallocQueue._pre_alloc_fill_len)."""
    if getattr(req, "pd_rebootstrap_in_progress", False):
        return len(req.origin_input_ids) + len(req.output_ids)
    return len(req.origin_input_ids) + max(len(req.output_ids) - 1, 0)


class CorrectorContext:
    """The last window of projected target keys and values for each request."""

    def __init__(self, corrector: TransformerCorrector, *, pool, req_pool_rows: int):
        from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing

        window = corrector.context_window
        kv_weight = corrector.blocks[0].cross_kv.weight
        # Only the ring's addressing and min_pos are used: the window is local to
        # this rank and never transferred, so it needs no custom memory pool.
        self.ring = DFlashDraftKVRing(
            rows_per_req=window,
            req_pool_rows=req_pool_rows,
            window_left=window - 1,
            dcp_size=1,
            dcp_rank=0,
            pool=pool,
            device=kv_weight.device,
        )
        # The req_generation each slot's floor was recorded at. Keyed by the
        # slot's allocation count, not the request id: a slot reused by the same
        # request (retract and readmit) still gets a fresh floor.
        self._floor_generation = torch.full((req_pool_rows,), -1, dtype=torch.int64)
        self.offsets = torch.arange(-window, 0, device=kv_weight.device)
        self.kv = kv_weight.new_zeros(
            (1 + req_pool_rows * window, len(corrector.blocks), kv_weight.shape[0])
        )

    def extend_locs(
        self,
        batch: "ScheduleBatch",
        positions: torch.Tensor,
        extend_lens: torch.Tensor,
        req_generation: torch.Tensor,
        seq_ends: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``seq_ends`` defaults to ``batch.seq_lens``; the worker passes the ends
        its draft KV ring uses (prefix plus extend lengths)."""
        self._record_floors(batch.reqs, batch.prefix_lens, req_generation)
        return self.ring.extend_locs(
            req_pool_indices=batch.req_pool_indices,
            positions=positions,
            extend_lens=extend_lens,
            seq_ends=batch.seq_lens if seq_ends is None else seq_ends,
        )

    def start_windows(self, reqs, req_generation: torch.Tensor) -> None:
        """PD decode: a transferred request arrives without its window, so the
        window starts at the request's first decode position."""
        self._record_floors(
            reqs, [_decode_window_start(req) for req in reqs], req_generation
        )

    def _record_floors(self, reqs, floors, req_generation: torch.Tensor) -> None:
        """Set a slot's floor on its first extend after the slot is allocated;
        ``req_generation`` is the req pool's per-slot allocation count."""
        slots = torch.tensor([req.kv.req_pool_idx for req in reqs], dtype=torch.int64)
        if not slots.numel():
            return
        generation = req_generation.cpu()[slots]
        fresh = self._floor_generation[slots] != generation
        if not bool(fresh.any()):
            return
        slots = slots[fresh]
        self._floor_generation[slots] = generation[fresh]
        floors = torch.tensor([int(f) for f in floors], dtype=torch.int32)[fresh]
        device = self.ring.min_pos.device
        self.ring.min_pos[slots.to(device, non_blocking=True)] = floors.to(
            device, non_blocking=True
        )

    def verify_locs(
        self,
        req_pool_indices: torch.Tensor,
        positions: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> torch.Tensor:
        steps = torch.arange(positions.shape[1], device=positions.device)
        # A block may be longer than the window. Only its last committed window
        # has unique ring addresses and will be visible to the next proposal.
        end = commit_lens[:, None]
        keep = (steps < end) & (steps >= end - self.ring.span)
        locs = self.ring.locs(req_pool_indices[:, None], positions)
        return torch.where(keep, locs, 0).flatten()

    def write(self, locs: torch.Tensor, context_kv: torch.Tensor) -> None:
        self.kv[locs] = context_kv

    def gather(
        self,
        req_pool_indices: torch.Tensor,
        anchor_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = anchor_positions[:, None] + self.offsets
        valid = positions >= self.ring.min_pos[req_pool_indices, None]
        locs = self.ring.locs(req_pool_indices[:, None], positions)
        context = self.kv[locs].masked_fill_(~valid[:, :, None, None], 0)
        return context, valid


# --- Single-kernel rollouts (kernels/ops/speculative/d1b_rollout.py, d1m_rollout.py,
# d1o_rollout.py), the request-sharded rollout and the one-gather candidate pool
# (d2_pool.py). Each module replaces TransformerCorrector.propose, or the pool step,
# for the blocks its plan covers (pool 2048, no uncorrected slot, 1-8 slots). ---


class _SingleKernelPath(msgspec.Struct, frozen=True, kw_only=True):
    """How one block runs: the batch's tier, and under the request-sharded rollout
    this rank's chunk [row_lo, row_lo + rows) of ``chunk`` rows and its tier."""

    tier: str
    rsr: bool
    chunk: int
    row_lo: int
    rows: int
    chunk_tier: str
    chunk_window: bool


def single_kernel_tier(
    bs: int, has_d1b: bool, d1b_max_b: int, has_d1m: bool, d1m_max_b: int, has_d1o: bool
) -> Optional[str]:
    """The rollout tier of a batch: d1b up to its bound, then d1m, then d1o; None
    for the per-slot or batched rollout. Rank-uniform: bs, the voted modules and
    the process environment are the same on every rank."""
    if has_d1b and bs <= d1b_max_b:
        return "d1b"
    if has_d1m and bs <= d1m_max_b:
        return "d1m"
    if has_d1o:
        return "d1o"
    return None


def _env_on(name: str) -> bool:
    import os

    return os.environ.get(name, "0") == "1"


def _env_int(name: str, default: int) -> int:
    import os

    return int(os.environ.get(name, "") or default)


class _SingleKernelRollouts:
    """The engaged modules of one CorrectorDraftSampler. Every module is built on
    every rank and engaged only if every rank built it (one all-reduce each, at
    construction, before any capture), so all ranks take the same path."""

    @classmethod
    def build(cls, sampler: "CorrectorDraftSampler") -> Optional["_SingleKernelRollouts"]:
        words = ("SGLANG_DV2_D1B", "SGLANG_DV2_D1M", "SGLANG_DV2_D1O", "SGLANG_DV2_D2")
        if not any(_env_on(w) for w in words):
            return None
        return cls(sampler)

    def __init__(self, sampler: "CorrectorDraftSampler"):
        import logging

        # The modules come with this package's dflash kernels (its module finder).
        import sglang.kernels.ops.speculative.dflash_dv2  # noqa: F401
        from sglang.kernels.ops.speculative.d1b_rollout import (
            D1bDecline,
            dv2_rsr_rollout,
            dv2_rsr_stride,
        )

        self._rsr_rollout = dv2_rsr_rollout
        corrector, lm_head = sampler.corrector, sampler.lm_head
        group = sampler.tp_group
        device = lm_head.weight.device
        self.tp = int(getattr(group, "world_size", 1)) if group is not None else 1
        self.rank = int(getattr(group, "rank_in_group", 0)) if group is not None else 0
        self.slots = sampler.block_size - 1
        self.max_bs = int(sampler.max_bs)
        # The modules' plan: a 2048 pool over every slot (no uncorrected slot).
        plan_ok = (
            sampler.num_unary_slots == 0
            and sampler.rollout_pool_size == sampler.candidate_pool_size == 2048
        )
        rollout_kw = dict(
            num_slots=self.slots,
            num_unary_slots=sampler.num_unary_slots,
            candidate_pool_size=sampler.candidate_pool_size,
            max_bs=sampler.max_bs,
        )

        def engage(name, build, decline):
            if not _env_on(f"SGLANG_DV2_{name.upper()}"):
                return None, "off"
            module, why = None, ""
            if not plan_ok:
                why = (
                    f"pool {sampler.rollout_pool_size} / {sampler.candidate_pool_size}, "
                    f"uncorrected slots {sampler.num_unary_slots}"
                )
            else:
                try:
                    module = build()
                except decline as e:
                    why = str(e)[:200]
                except Exception as e:  # noqa: BLE001
                    # Any other build error (nvcc, the library load, the module
                    # files) declines too: every rank must reach the vote below.
                    why = f"{type(e).__name__}: {str(e)[:200]}"
            flag = torch.tensor([1 if module is not None else 0], dtype=torch.int32, device=device)
            if self.tp > 1:
                flag = (group.all_reduce(flag.clone()) == self.tp).to(flag.dtype)
            if int(flag.item()) == 1:
                return module, "ENGAGED"
            return None, "DECLINED (" + (why or "another rank declined") + ")"

        def rollout(cls_path, name):
            def build():
                import importlib

                mod = importlib.import_module(f"sglang.kernels.ops.speculative.{cls_path}")
                return getattr(mod, name)(corrector, sampler.embed_proj, **rollout_kw)

            return build

        self.d1b, self.d1b_state = engage("d1b", rollout("d1b_rollout", "D1bRollout"), D1bDecline)
        self.d1o, self.d1o_state = engage("d1o", rollout("d1o_rollout", "D1oRollout"), D1bDecline)
        self.d1m, self.d1m_state = engage("d1m", rollout("d1m_rollout", "D1mRollout"), D1bDecline)
        self.d1m_max_b = _env_int("SGLANG_DV2_D1M_MAX_B", 44)
        d1b_default = 8 if self.d1m is not None else (24 if self.d1o is not None else 40)
        self.d1b_max_b = _env_int("SGLANG_DV2_D1B_MAX_B", d1b_default)

        def build_d2():
            from sglang.kernels.ops.speculative.d2_pool import D2Pool

            return D2Pool(
                lm_head=lm_head,
                tp_group=group,
                vocab_size=sampler.vocab_size,
                num_slots=self.slots,
                num_unary_slots=sampler.num_unary_slots,
                candidate_pool_size=sampler.candidate_pool_size,
                max_bs=sampler.max_bs,
            )

        from sglang.kernels.ops.speculative.d2_pool import D2Decline

        # The pool's all-gather runs on NCCL unless SGLANG_DV2_D2_MM=1 (_d2_multimem).
        self.d2, self.d2_state = engage("d2", build_d2, D2Decline)
        self.d2_mm, self.d2_mm_calls = False, 0
        if self.d2 is not None and _env_on("SGLANG_DV2_D2_MM"):
            self.d2_state += " " + self._d2_multimem(group, device)
        if self.d2 is not None and sampler.packed_pool:
            self.d2_state += " (in place of the packed pool)"
        self.d2_calls = 0
        # Request-sharded rollout: each rank rolls out ceil(bs / tp) requests with
        # the chunk's tier, then one all-gather of picks and q (NCCL).
        self.rsr, self.rsr_state = False, "off"
        self.rsr_min_b = _env_int("SGLANG_DV2_RSR_MIN_B", 2)
        self.chunk_window = False
        self.send = self.recv = None
        if _env_on("SGLANG_DV2_RSR"):
            if self.tp <= 1:
                self.rsr_state = "DECLINED (tp 1)"
            elif self.d1b is None and self.d1m is None and self.d1o is None:
                self.rsr_state = "DECLINED (no d1b / d1m / d1o rollout engaged)"
            else:
                self.rsr = True
                rows = self.tp * -(-sampler.max_bs // self.tp)
                pool = max(1, sampler.candidate_pool_size if sampler.sampling_enabled else 1)
                self.picks = torch.empty((rows, self.slots), dtype=torch.int64, device=device)
                self.q = torch.empty((rows, self.slots, pool), dtype=torch.float32, device=device)
                gather = "two NCCL all-gathers"
                if sampler.sampling_enabled:
                    stride = dv2_rsr_stride(-(-sampler.max_bs // self.tp), self.slots, sampler.candidate_pool_size)
                    self.send = torch.empty((stride,), dtype=torch.uint8, device=device)
                    self.recv = torch.empty((self.tp * stride,), dtype=torch.uint8, device=device)
                    gather = "one fused NCCL all-gather"
                    self.chunk_window = _env_on("SGLANG_DV2_RSRW")
                self.rsr_state = (
                    f"ENGAGED (tp {self.tp} rank {self.rank} min_b {self.rsr_min_b}, {gather}"
                    + (", chunk-only window gather" if self.chunk_window else "")
                    + ")"
                )
        self._gather = group.all_gather_into_tensor if group is not None else None
        # SGLANG_DV2_RSR_MM=1: the fused gather (send -> recv bytes, rank-major) on the
        # ordered multimem all-gather over the same group; any decline keeps NCCL.
        self._rsr_gather = self._gather
        self.rsr_mm_calls = self.rsr_mm_nccl_calls = 0
        if self.rsr and self.send is not None and _env_on("SGLANG_DV2_RSR_MM"):
            mm = self._rsr_multimem(group, int(self.send.numel()), device)
            self.rsr_state = self.rsr_state[:-1] + f", {mm})"
        self._paths_logged: set = set()
        self._logger = logging.getLogger(__name__)
        self._logger.info(
            "DFLASH corrector single-kernel rollouts tp_rank=%d: d1b=%s (max_b %d) "
            "d1m=%s (max_b %d) d1o=%s d2=%s rsr=%s",
            self.rank,
            self.d1b_state,
            self.d1b_max_b,
            self.d1m_state,
            self.d1m_max_b,
            self.d1o_state,
            self.d2_state,
            self.rsr_state,
        )

    def _tier(self, bs: int) -> Optional[str]:
        return single_kernel_tier(
            bs,
            self.d1b is not None,
            self.d1b_max_b,
            self.d1m is not None,
            self.d1m_max_b,
            self.d1o is not None,
        )

    def path(
        self, bs: int, sampling: Optional[CorrectorSampling], in_cuda_graph: bool
    ) -> Optional[_SingleKernelPath]:
        """The block's path, or None for TransformerCorrector.propose. Inputs are
        rank-uniform (bs, the voted modules, the environment); a captured bs bakes
        in one path. Captured blocks of 2..max_bs rows only: the modules' buffers
        hold max_bs rows, and the pool step returns its candidate pool for every
        captured batch above one row (_domino_prefers_tp_candidate_pool), while an
        eager round may return none; those blocks keep the stock rollout."""
        if not in_cuda_graph or not 1 < bs <= self.max_bs:
            return None
        tier = self._tier(bs)
        if tier is None:
            return None
        rsr = self.rsr and bs >= self.rsr_min_b
        chunk = -(-bs // self.tp) if rsr else bs
        row_lo = self.rank * chunk if rsr else 0
        rows = max(0, min(chunk, bs - row_lo)) if rsr else bs
        fused = rsr and self.send is not None and sampling is not None
        path = _SingleKernelPath(
            tier=tier,
            rsr=rsr,
            chunk=chunk,
            row_lo=row_lo,
            rows=rows,
            chunk_tier=self._tier(chunk) if rsr else tier,
            chunk_window=fused and self.chunk_window,
        )
        if bs not in self._paths_logged:
            self._paths_logged.add(bs)
            self._logger.info(
                "DFLASH corrector rollout path tp_rank=%d bs=%d: %s",
                self.rank,
                bs,
                f"rsr chunk {chunk} rows [{row_lo}, {row_lo + rows}) tier {path.chunk_tier}"
                f"{', chunk windows' if path.chunk_window else ''}"
                if rsr
                else f"tier {tier}",
            )
        return path

    def _rsr_multimem(self, group, stride: int, device) -> str:
        """Build the multimem state for the fused RSR gather on GROUP (collective, eager,
        before capture), voted over the group; the gather-mode words for the engage line."""
        import logging

        from sglang.srt.distributed.device_communicators import triton_symm_mem_ag as ag

        state, why = None, ""
        if stride % 16:
            why = f"{stride} bytes a rank is not 16-byte aligned"
        else:
            try:
                state = ag.create_state(
                    group=group.device_group,
                    rank_in_group=self.rank,
                    max_tokens=1,
                    hidden_size=(stride // 2) * self.tp,
                    device=device,
                )
                if state.symm_mem_hdl.multicast_ptr == 0:
                    state, why = None, "no multicast for this group"
            except Exception as e:  # noqa: BLE001
                # Every rank must reach the vote below.
                state, why = None, f"{type(e).__name__}: {str(e)[:200]}"
        flag = torch.tensor([1 if state is not None else 0], dtype=torch.int32, device=device)
        flag = (group.all_reduce(flag.clone()) == self.tp).to(flag.dtype)
        if int(flag.item()) != 1:
            if why:
                logging.getLogger(__name__).warning(
                    "DFLASH corrector RSR multimem gather declined tp_rank=%d: %s", self.rank, why
                )
            return "multimem DECLINED, NCCL"

        nccl = self._gather

        def gather(out, inp):
            # inp: this rank's slot bytes; returns the rank-major [tp][slot] bytes NCCL
            # writes to out, as a view valid until the next call. The kernel stores
            # 16-byte words, so any other slot stays on NCCL (the same choice on every
            # rank: the slot size and the send buffer are rank-uniform).
            if inp.numel() % 16 or inp.data_ptr() % 16:
                self.rsr_mm_nccl_calls += 1
                nccl(out, inp)
                return None
            self.rsr_mm_calls += 1
            half = inp.view(torch.bfloat16).view(1, -1)
            return ag.all_gather_inner(
                state, half, tp_hidden_dim=half.shape[1] * self.tp, safe=False, ordered=True
            ).view(torch.uint8).reshape(-1)

        self._rsr_gather = gather
        return f"multimem ordered, {self.tp * stride / 2**20:.2f} MB symmetric"

    def _d2_multimem(self, group, device) -> str:
        """SGLANG_DV2_D2_MM=1: the D2 pool's all-gather (each rank's [B][RB] local
        records -> the rank-major [tp][B][RB] bytes global_c reads) on the ordered
        multimem all-gather over this sampler's own group, for B up to
        SGLANG_DV2_D2_MM_MAX_B (default: the pool's max_bs); larger B keeps NCCL.
        Collective (eager, before capture), voted over the group. The module's own
        enable_gather is not used: it builds over get_tp_group() and gathers with
        the relaxed entry barrier. The words for the d2 engage state."""
        import logging

        from sglang.srt.distributed.device_communicators import triton_symm_mem_ag as ag

        d2 = self.d2
        logger = logging.getLogger(__name__)
        mb = max(0, min(_env_int("SGLANG_DV2_D2_MM_MAX_B", d2.max_bs), d2.max_bs))
        stride = mb * int(d2.RB)
        if self.tp <= 1 or group is None or mb == 0:
            return "(multimem off: tp 1 or max_b 0, NCCL)"
        state, why = None, ""
        if int(d2.RB) % 16 or d2.lbuf.data_ptr() % 16:
            why = f"{int(d2.RB)} bytes a request or the send buffer is not 16-byte aligned"
        else:
            try:
                state = ag.create_state(
                    group=group.device_group,
                    rank_in_group=self.rank,
                    max_tokens=1,
                    hidden_size=(stride // 2) * self.tp,
                    device=device,
                )
                if state.symm_mem_hdl.multicast_ptr == 0:
                    state, why = None, "no multicast for this group"
            except Exception as e:  # noqa: BLE001
                # Every rank must reach the vote below.
                state, why = None, f"{type(e).__name__}: {str(e)[:200]}"
        flag = torch.tensor([1 if state is not None else 0], dtype=torch.int32, device=device)
        flag = (group.all_reduce(flag.clone()) == self.tp).to(flag.dtype)
        if int(flag.item()) != 1:
            logger.warning(
                "DFLASH corrector D2 multimem gather declined tp_rank=%d: %s",
                self.rank,
                why or "another rank declined",
            )
            return "(multimem off, NCCL)"

        def gather(st, half, *, tp_hidden_dim, skip_entry_sync=False, safe=False):
            # D2Pool.scores: half is this rank's lbuf[:B * RB] as one BF16 row (a
            # dtype view); returns the rank-major [1, tp * B * RB / 2] view of the
            # symmetric buffer, valid until the next call. The entry barrier always
            # runs (a peer stores call i + 1 only after every rank has launched it,
            # i.e. finished call i's global_c on its stream).
            if self.d2_mm_calls == 0:
                logger.info(
                    "DFLASH corrector D2 pool gather on multimem tp_rank=%d: first call "
                    "%d bytes a rank",
                    self.rank,
                    2 * int(half.numel()),
                )
            self.d2_mm_calls += 1  # host count: captures + eager calls
            return ag.all_gather_inner(
                st, half, tp_hidden_dim=tp_hidden_dim, safe=False, ordered=True
            )

        d2.vpg, d2.mm_max_b, d2.mm_skip_entry, d2._ag_inner = state, mb, False, gather
        d2.mm_state = "ENGAGED (multimem ordered)"
        self.d2_mm = True
        return f"(multimem ordered, B <= {mb}, {self.tp * stride / 2**20:.2f} MB symmetric)"

    def d2_pool_probe(self, bs: int, tp_group) -> Optional[tuple[int, int]]:
        """With SGLANG_DV2_D2_MM: (rows compared, rows that differ across the group)
        of the last D2 call's candidate ids and scores (global_c over the same
        gathered bytes on every rank, so equal on every rank); None when off. Eager,
        after a draft round (the pick probe's cadence); the buffers hold the last
        round's rows until the next replay."""
        if not self.d2_mm or tp_group is None or tp_group.world_size <= 1:
            return None
        d2 = self.d2
        n = max(0, min(int(bs), int(d2.max_bs)))
        if n == 0:
            return (0, 0)
        ids = d2.ids[:n].reshape(n, -1)
        sc = d2.sc[:n].reshape(n, -1).view(torch.int64)
        local = torch.cat((ids, sc), dim=1).reshape(1, -1).contiguous()
        rows = tp_group.all_gather(local, dim=0).view(tp_group.world_size, n, -1)
        return n, int((rows != rows[:1]).any(dim=2).any(dim=0).sum().item())

    def rollout(self, path: _SingleKernelPath, *, bs: int, sampling, **kw):
        """(picks [bs, slots], q [bs, slots, pool] or None), as TransformerCorrector.propose."""
        if not path.rsr:
            return getattr(self, path.tier).propose(sampling=sampling, **kw)
        mods = {"d1b": self.d1b, "d1m": self.d1m, "d1o": self.d1o}
        fused = self.send is not None and sampling is not None
        out = self._rsr_rollout(
            mods=mods,
            tier_of=self._tier,
            gather=self._rsr_gather,
            tp=self.tp,
            rank=self.rank,
            bs=bs,
            kw=kw,
            sampling=sampling,
            picks_buf=self.picks,
            q_buf=self.q,
            send_buf=self.send if fused else None,
            recv_buf=self.recv if fused else None,
            ctx_local=path.chunk_window,
        )
        return out[0], out[1]


class CorrectorDraftSampler:
    """Corrector rollout over a draft block: eager, or captured in the draft graph."""

    def __init__(
        self,
        *,
        corrector: TransformerCorrector,
        context: CorrectorContext,
        embedding: Callable,
        lm_head: nn.Module,
        embed_proj: nn.Sequential,
        tp_group,
        vocab_size: int,
        block_size: int,
        num_unary_slots: int,
        candidate_pool_size: int,
        sampling_enabled: bool,
        max_bs: int,
    ):
        self.corrector = corrector
        self.context = context
        self.token_inputs = corrector.token_table(embedding, vocab_size)
        self.lm_head = lm_head
        self.embed_proj = embed_proj
        self.tp_group = tp_group
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.num_unary_slots = num_unary_slots
        self.candidate_pool_size = candidate_pool_size
        self.sampling_enabled = sampling_enabled
        self.max_bs = max_bs
        envs = _corrector_envs

        # Read once: the draft graphs capture whichever pool step this selects.
        self.packed_pool = envs.SGLANG_DFLASH_CORRECTOR_PACKED_POOL.get()
        # The candidate pool corrector_unary_scores returns, 0 for none.
        pool_size = min(candidate_pool_size, vocab_size)
        corrected = block_size - 1 - num_unary_slots
        self.rollout_pool_size = (
            pool_size if corrected > 0 and 0 < pool_size < vocab_size else 0
        )
        device, slots = lm_head.weight.device, block_size - 1
        # Read by the worker after a replay; the address is baked into the graph.
        self.out = torch.empty((max_bs * slots,), dtype=torch.int64, device=device)
        # The sampled draw's inputs, staged before a replay, and its outputs.
        pool = candidate_pool_size if sampling_enabled else 0
        self.temperatures = torch.ones((max_bs,), dtype=torch.float32, device=device)
        self.greedy_mask = torch.ones((max_bs,), dtype=torch.bool, device=device)
        self.noise = torch.empty((max_bs, pool), dtype=torch.float32, device=device)
        self.candidate_out = torch.empty(
            (max_bs, slots, pool), dtype=torch.int64, device=device
        )
        self.q_out = torch.empty(
            (max_bs, slots, pool), dtype=torch.float32, device=device
        )
        # Single-kernel rollouts, request-sharded rollout and the one-gather pool
        # (SGLANG_DV2_D1B / _D1M / _D1O, SGLANG_DV2_RSR, SGLANG_DV2_D2); None when
        # none is set.
        self.single_kernel = _SingleKernelRollouts.build(self)

    def stage_sampling_params(self, *, bs: int, sampling_info) -> None:
        if not self.sampling_enabled:
            return
        temperatures, greedy_mask = _sampling_params(
            bs=bs, sampling_info=sampling_info, device=self.out.device
        )
        self.temperatures[:bs].copy_(temperatures)
        self.greedy_mask[:bs].copy_(greedy_mask)

    def eager_sampling(self, *, bs: int, sampling_info) -> Optional[CorrectorSampling]:
        """The sampling state of a block that runs outside the draft graph."""
        if not self.sampling_enabled:
            return None
        device = self.out.device
        temperatures, greedy_mask = _sampling_params(
            bs=bs, sampling_info=sampling_info, device=device
        )
        return CorrectorSampling(
            temperatures=temperatures,
            greedy_mask=greedy_mask,
            noise=torch.empty(
                (bs, self.candidate_pool_size), dtype=torch.float32, device=device
            ),
        )

    def propose(
        self,
        *,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        req_pool_indices: torch.Tensor,
        positions: torch.Tensor,
        in_cuda_graph: bool,
        sampling: Optional[CorrectorSampling] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """[batch, block_size - 1] proposals for a draft block given token-major.

        With ``sampling``, also each slot's candidates and their q, both
        [batch, block_size - 1, K], for the accept.
        """
        bs = hidden_states.shape[0] // self.block_size
        hidden = hidden_states.view(bs, self.block_size, -1)[:, 1:]
        sk = self.single_kernel
        path = sk.path(bs, sampling, in_cuda_graph) if sk is not None else None
        # A block's first position is its anchor's.
        anchor_positions = positions.view(bs, self.block_size)[:, 0]
        if path is not None and path.chunk_window:
            # This rank rolls out only its chunk, so it gathers only its windows.
            context_kv = context_mask = None
            if path.rows > 0:
                lo = path.row_lo
                context_kv, context_mask = self.context.gather(
                    req_pool_indices[lo : lo + path.rows],
                    anchor_positions[lo : lo + path.rows],
                )
        else:
            context_kv, context_mask = self.context.gather(
                req_pool_indices, anchor_positions
            )
        anchors = input_ids.view(bs, self.block_size)[:, 0]
        first_slot = self.corrector.start_rollout(
            hidden=hidden,
            anchors=anchors,
            context_kv=context_kv,
            context_mask=context_mask,
            token_inputs=self.token_inputs,
            embed_proj=self.embed_proj,
            pool_size=self.rollout_pool_size,
            in_cuda_graph=in_cuda_graph,
            single_kernel=None if path is None else path.tier,
        )
        if sk is not None and sk.d2 is not None and bs <= sk.d2.max_bs:
            unary_picks, unary_scores, candidate_ids = sk.d2.scores(hidden)
            sk.d2_calls += 1
        else:
            unary_picks, unary_scores, candidate_ids = corrector_unary_scores(
                hidden,
                self.lm_head,
                tp_group=self.tp_group,
                vocab_size=self.vocab_size,
                num_unary_slots=self.num_unary_slots,
                candidate_pool_size=self.candidate_pool_size,
                in_cuda_graph=in_cuda_graph,
                packed_pool=self.packed_pool,
            )
        if candidate_ids is None:
            sampling = None
        if path is not None:
            # After the pool step; the first slot never forked (start_rollout above).
            assert first_slot is None
            if candidate_ids is None:
                raise RuntimeError(
                    f"DFLASH corrector single-kernel {path.tier} rollout at bs={bs}: "
                    "the pool step returned no candidate pool"
                )
            tokens, q_rows = sk.rollout(
                path,
                bs=bs,
                hidden=hidden,
                anchors=anchors,
                context_kv=context_kv,
                context_mask=context_mask,
                token_inputs=self.token_inputs,
                embed_proj=self.embed_proj,
                unary_picks=unary_picks,
                unary_scores=unary_scores,
                candidate_ids=candidate_ids,
                sampling=sampling,
            )
        else:
            tokens, q_rows = self.corrector.propose(
                hidden=hidden,
                anchors=anchors,
                context_kv=context_kv,
                context_mask=context_mask,
                token_inputs=self.token_inputs,
                embed_proj=self.embed_proj,
                unary_picks=unary_picks,
                unary_scores=unary_scores,
                candidate_ids=candidate_ids,
                sampling=sampling,
                first_slot=first_slot,
            )
        if q_rows is None:
            return tokens, None, None
        num_unary_slots, pool = unary_picks.shape[1], q_rows.shape[-1]
        # An uncorrected slot is a point mass on a pick that may sit outside the
        # pool: its row repeats the pick, with q = 1 on every copy.
        candidates = torch.cat(
            (
                unary_picks[:, :, None].expand(-1, -1, pool),
                candidate_ids[:, None, :].expand(-1, q_rows.shape[1], -1),
            ),
            dim=1,
        )
        q_rows = torch.cat(
            (q_rows.new_ones((bs, num_unary_slots, pool)), q_rows), dim=1
        )
        return tokens, candidates, q_rows

    def capture_hook(self, runner, out, forward_batch, num_tokens) -> None:
        """Draft graph tail hook. The request slots and positions it reads are the
        graph's own input buffers, so a replay stages only the sampling parameters."""
        del runner, num_tokens
        bs = out.hidden_states.shape[0] // self.block_size
        sampling = None
        if self.sampling_enabled:
            sampling = CorrectorSampling(
                temperatures=self.temperatures[:bs],
                greedy_mask=self.greedy_mask[:bs],
                noise=self.noise[:bs],
            )
        tokens, candidates, q_rows = self.propose(
            hidden_states=out.hidden_states,
            input_ids=forward_batch.input_ids,
            req_pool_indices=forward_batch.req_pool_indices,
            positions=forward_batch.positions,
            in_cuda_graph=True,
            sampling=sampling,
        )
        self.out[: tokens.numel()].copy_(tokens.reshape(-1))
        if q_rows is not None:
            self.candidate_out[:bs].copy_(candidates)
            self.q_out[:bs].copy_(q_rows)
