"""SGLANG_SIMULATE_ACC_LEN draws ignore the process RNG, so TP ranks draw alike."""

import random
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import dflash_worker_v2 as dflash_mod
from sglang.srt.speculative.dspark_components.dspark_verify import TargetVerifyExecutor
from sglang.srt.speculative.spec_utils import (
    sample_simulated_acc_len,
    simulated_acc_len_generator,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _dspark_draw(monkeypatch):
    executor = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
    executor.gamma = 5
    executor._simulate_acc_len = 3.5
    executor._simulated_num_correct_drafts = torch.zeros((1,), dtype=torch.int64)
    executor._simulated_acc_len_rng = simulated_acc_len_generator(17)
    executor.verify_epilogue = None

    def draw():
        executor.begin_simulated_step()
        return (
            executor._simulated_num_correct_drafts.item(),
            executor._simulated_bonus_seed,
        )

    return draw


def _dflash_draw(monkeypatch):
    monkeypatch.setattr(dflash_mod, "SIMULATE_ACC_LEN", 2.5)
    worker = SimpleNamespace(
        _selector_sample=None,
        _tp_sync=SimpleNamespace(sync=lambda site, tensor: None),
        _use_triton_accept_bonus=False,
        _simulated_acc_len_rng=simulated_acc_len_generator(17),
        block_size=4,
    )

    def draw():
        return dflash_mod.DFlashWorkerV2._accept_block(
            worker,
            candidates=torch.tensor([[9, 1, 2, 3]]),
            next_token_logits=torch.zeros(1, 4, 8),
            sampling_info=SimpleNamespace(facts=SamplingFacts(all_greedy=True)),
            draft_input=object(),
            prefix_lens=torch.tensor([3]),
            bs=1,
        ).accept_lens.item()

    return draw


@pytest.mark.parametrize("mean", [0, 2.5])
def test_dflash_held_row_retries_the_same_block(monkeypatch, mean):
    monkeypatch.setattr(dflash_mod, "SIMULATE_ACC_LEN", mean)
    monkeypatch.setattr(dflash_mod, "SIMULATE_ACC_METHOD", "match-expected")
    monkeypatch.setattr(dflash_mod, "SIMULATE_ACC_TOKEN_MODE", "real-draft-token")
    worker = dflash_mod.DFlashWorkerV2.__new__(dflash_mod.DFlashWorkerV2)
    worker._selector_sample = None
    worker._tp_sync = SimpleNamespace(sync=lambda site, tensor: None)
    worker._use_triton_accept_bonus = False
    worker._simulated_acc_len_rng = simulated_acc_len_generator(3)
    worker.device = torch.device("cpu")
    worker.block_size = 4
    a = SimpleNamespace(turns_steps=2, turns_holds=0, turns_draft=None)
    b = SimpleNamespace(turns_steps=2, turns_holds=0, turns_draft=None)

    def run(reqs, held, draft):
        batch = SimpleNamespace(
            reqs=reqs, turns_held_cpu=held, turns_held=torch.tensor(held)
        )
        for req, hold in zip(reqs, held):
            req.turns_steps += 1
            req.turns_holds += hold
        candidates = torch.tensor([[10, draft, 12, 13]] * len(reqs))
        worker._turns_candidates(batch, candidates)
        return worker._accept_block(
            candidates=candidates,
            next_token_logits=None,
            sampling_info=None,
            draft_input=None,
            prefix_lens=torch.full((len(reqs),), 50),
            bs=len(reqs),
            target_predict=torch.tensor([[11, 12, 13, 14]] * len(reqs)),
            turns_batch=batch,
        )

    first = run([a, b], [True, False], 11)
    second = run([b, a], [False, True], 99)
    for result, row in [(first, 0), (second, 1)]:
        assert result.accept_lens[row] == result.num_correct_drafts[row] == 0
        assert result.new_seq_lens[row] == 50
        assert result.bonus_tokens[row] == 10
    retry = run([a], [False], 98)
    assert retry.accept_lens[0] > 0
    if mean:
        # One forced length per step for the whole batch, held rows or not.
        rng = simulated_acc_len_generator(3)
        want = [
            sample_simulated_acc_len(mean, "match-expected", 4, generator=rng)
            for _ in range(3)
        ]
        got = [first.accept_lens[1], second.accept_lens[0], retry.accept_lens[0]]
        assert [int(n) for n in got] == want
    else:
        assert retry.accept_lens[0] == first.accept_lens[1]
        assert retry.bonus_tokens[0] == first.bonus_tokens[1]
        assert torch.equal(retry.tokens[0], first.tokens[1])


@pytest.mark.parametrize("make_draw", [_dspark_draw, _dflash_draw])
def test_ranks_draw_alike_whatever_else_reads_the_process_rng(make_draw, monkeypatch):
    ranks = [make_draw(monkeypatch) for _ in range(2)]
    draws = [[], []]
    for step in range(40):
        for rank, draw in enumerate(ranks):
            # rank 1 consumes the process RNG more often than rank 0
            random.seed(rank)
            torch.manual_seed(rank)
            for _ in range(rank * step):
                random.random()
                torch.rand(1)
            draws[rank].append(draw())
    assert draws[0] == draws[1]
    assert len(set(draws[0])) > 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
