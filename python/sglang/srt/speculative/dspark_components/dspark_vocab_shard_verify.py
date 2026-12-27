"""SGLANG_DSPARK_VOCAB_SHARD_VERIFY=2: the DSpark target verify keeps its FP32 logits
on each rank's vocabulary shard, and the sampled chain accept runs on the shards
(kernels/ops/speculative/dspark/vocab_shard_verify.py). Batches it cannot serve
gather the real rows and take the stock accept."""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.kernels.ops.speculative.dspark.dspark_accept import CapCorrectLen
from sglang.kernels.ops.speculative.dspark.vocab_shard_verify import (
    ShardComm,
    build_kernels,
    sharded_chain_accept,
)
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.verify_accept import ChainAccept
from sglang.srt.speculative.dspark_components.dspark_verify import build_chain_accept
from sglang.srt.speculative.sharded_verify import gather_full_logits
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite

logger = logging.getLogger(__name__)


def vocab_shard_verify_level() -> int:
    return envs.SGLANG_DSPARK_VOCAB_SHARD_VERIFY.get()


class VocabShardVerify:
    def __init__(self, *, target_model, device, static_verify: bool) -> None:
        # Compact / ragged layouts and the verify epilogue read full-width logits rows.
        if not static_verify:
            raise ValueError(
                "SGLANG_DSPARK_VOCAB_SHARD_VERIFY=2 needs SGLANG_RAGGED_VERIFY_MODE=static "
                "without the DSpark verify epilogue."
            )
        # These observers read the target logits whole.
        if (
            envs.SGLANG_DSPARK_STS_COLLECT_PATH.get()
            or envs.SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS.get()
            or envs.SGLANG_DSPARK_BLOCK_ACCEPT_ESTIMATE_PATH.get()
        ):
            raise ValueError(
                "SGLANG_DSPARK_VOCAB_SHARD_VERIFY=2 does not serve the DSpark debug "
                "observers that read the full target logits; unset one of them."
            )
        parallel = get_parallel()
        self.group = (
            parallel.attn_tp_group if parallel.enable_dp_lm_head else parallel.tp_group
        )
        processors = [
            m for m in target_model.modules() if isinstance(m, LogitsProcessor)
        ]
        assert len(processors) == 1, len(processors)
        # Before the target verify graphs are captured: they keep the shard.
        processors[0].verify_keeps_vocab_shards = True
        group = self.group
        self.comm = ShardComm(
            world=group.world_size,
            all_gather=group.all_gather_into_tensor,
            all_reduce_sum=lambda t: torch.distributed.all_reduce(
                t, group=group.device_group
            ),
        )
        self.seed = torch.zeros((2,), dtype=torch.int32, device=device)
        # JIT-build at boot, not at the first verify step.
        build_kernels()
        # Pinned host masks of copies in flight, kept alive until their event completes.
        self._host_masks: list = []
        self.num_sharded = 0
        self.num_gathered = 0
        if group.rank_in_group == 0:
            logger.info(
                "DSpark verify keeps the logits on %d vocab shards "
                "(SGLANG_DSPARK_VOCAB_SHARD_VERIFY=2).",
                group.world_size,
            )

    @staticmethod
    def serves(*, batch, facts, sampling_info, draft_block) -> bool:
        """Rank-uniform: only the batch's sampling params and the draft's shape."""
        logits = draft_block.corrected_logits
        return (
            not facts.any_greedy
            and not facts.need_top_k
            and not facts.need_min_p
            and not facts.seeded
            and not (
                facts.watermark
                or facts.penalties
                or facts.logit_bias
                or facts.custom_logit_processor
                or facts.sanitize
            )
            and not batch.return_logprob
            and sampling_info.sampling_mask_batch_indices is None
            and not draft_block.greedy_draft
            and getattr(draft_block, "vocab_shard", None) is None
            and logits is not None
            and logits.dtype == torch.bfloat16
            and logits.stride(-1) == 1
        )

    def gather(self, logits_output, verify) -> None:
        """Replace the shard with the stock FP32 full-vocabulary logits (real rows),
        and the host grammar mask with the stock device copy."""
        mask = verify.grammar_mask
        if mask is not None and not mask.vocab_mask.is_cuda:
            verify.grammar_mask = mask._replace(
                vocab_mask=mask.vocab_mask.to(self.seed.device, non_blocking=True)
            )
        shard = logits_output.next_token_logits_vocab_shard
        logits_output.next_token_logits = gather_full_logits(
            logits_output.next_token_logits, shard, self.group
        )
        logits_output.next_token_logits_vocab_shard = None
        self.num_gathered += 1

    def accept(
        self,
        *,
        logits_output,
        grammar_mask,
        sampling_info,
        draft_block,
        verify_ids_2d: torch.Tensor,
        layout,
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
        gamma: int,
        verify_num_draft_tokens: int,
        tp_sync: SpecTpSync,
        simulated_correct_len: Optional[torch.Tensor],
    ) -> ChainAccept:
        shard = logits_output.next_token_logits_vocab_shard
        bs = verify_ids_2d.shape[0]
        self.seed.random_(-(2**31), 2**31 - 1)
        bitmask = None if grammar_mask is None else grammar_mask.vocab_mask
        self._host_masks = [(e, m) for e, m in self._host_masks if not e.query()]
        num_accept, bonus, sim_bonus = sharded_chain_accept(
            comm=self.comm,
            logits=logits_output.next_token_logits,
            vocab_start=shard.start,
            vocab_size=shard.vocab_size,
            bitmask=bitmask,
            temperatures=sampling_info.temperatures,
            top_ps=sampling_info.top_ps,
            draft_logits=draft_block.corrected_logits,
            draft_temperatures=draft_block.temperatures,
            candidates=verify_ids_2d,
            simulated_len=simulated_correct_len,
            seed=self.seed,
        )
        if bitmask is not None and not bitmask.is_cuda:
            done = torch.cuda.Event()
            done.record()
            self._host_masks.append((done, bitmask))
        self.num_sharded += 1
        if self.num_sharded == 1 and self.group.rank_in_group == 0:
            logger.info("DSpark sampled verify ran on the vocab shards (first step).")
        if layout is not None:
            correct_len, cap_trim_lens = CapCorrectLen.execute(
                correct_len=num_accept, verify_lens=layout.verify_lens
            )
        else:
            correct_len, cap_trim_lens = num_accept, torch.zeros_like(num_accept)
        return build_chain_accept(
            correct_len=correct_len,
            bonus=bonus if sim_bonus is None else sim_bonus,
            cap_trim_lens=cap_trim_lens,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens,
            tp_sync=tp_sync,
            sync_site=SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
            simulated_correct_len=simulated_correct_len,
        )
