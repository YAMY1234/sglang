"""One local prompt sharing the fixed-width DSpark target verify pass."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch

WIDTH = 8
MAX_GROUPS = 96


def short_turn_enabled() -> bool:
    # The admission module registers the switch. Standalone worker rigs use a stub.
    return (
        hasattr(envs, "SGLANG_ERGO_D_SHORT_TURN")
        and envs.SGLANG_ERGO_D_SHORT_TURN.get()
    )


@dataclass
class AllocatorLoan:
    req: Req
    cached: int
    slot: int
    fa_pages: object
    window_pages: object
    retired: int
    generation: int
    cancelled: bool = False
    closed: bool = False


class AllocatorStub:
    """Test-only loan over a row already owned by the ordinary allocator."""

    def __init__(self, pool=None, allocator=None, scheduler=None):
        self.pool = pool
        self.allocator = allocator
        self.scheduler = scheduler
        self.loan = None

    def active(self):
        return self.loan

    def offer(self, req):
        slot, cached = req.kv.req_pool_idx, req.prefix_len
        if not (
            cached > 0
            and cached % 64 == 0
            and 512 <= len(req.origin_input_ids) - cached <= 2048
        ):
            return None
        pages = (
            self.pool.req_to_token[slot, :cached:64] // 64
            if self.pool is not None
            else ()
        )
        window = pages[-8:]
        if self.allocator is not None:
            window = (
                self.allocator.translate_loc_from_full_to_swa(window.long() * 64) // 64
            )
        generation = int(self.pool.req_generation[slot]) if self.pool is not None else 0
        self.loan = AllocatorLoan(req, cached, slot, pages, window, cached, generation)
        return self.loan

    def rows_retired(self, loan, upto):
        assert not loan.closed and loan.retired < upto
        loan.retired = upto
        if self.scheduler is not None:
            loan.req.kv.commit_prealloc(upto)
        if upto - loan.cached >= 512:
            loan.window_pages = ()

    def prompt_done(self, loan, first_token):
        assert not loan.closed
        loan.closed = True
        self.loan = None
        if self.scheduler is not None:
            self.scheduler.batch_result_processor.commit_handoff_token(
                loan.req, first_token
            )

    def abort(self, loan):
        assert not loan.closed
        loan.closed = True
        self.loan = None
        if self.scheduler is not None:
            self.scheduler.request_retirer.abort(loan.req)


class ShortTurn:
    def __init__(self, req: Req, loan):
        self.req = req
        self.loan = loan
        self.slot = loan.slot
        self.generation = loan.generation
        self.length = len(req.origin_input_ids)
        self.submitted = self.retired = loan.cached
        self.aborted = False
        self.retire_step = None
        self.capture_logits = False

    def groups(self, bs: int) -> int:
        left = self.length - self.submitted
        if self.aborted or bs >= MAX_GROUPS:
            return 0
        return min(MAX_GROUPS - bs, (left + WIDTH - 1) // WIDTH, 128)

    def submit(self, bs: int) -> ShortTurnStep:
        k = self.groups(bs)
        assert k > 0
        start = self.submitted
        self.submitted = min(start + k * WIDTH, self.length)
        return ShortTurnStep(self, bs, start, self.submitted, k)


@dataclass
class ShortTurnStep:
    turn: ShortTurn
    bs: int
    start: int
    end: int
    k: int
    token_cpu: torch.Tensor | None = None
    last_logits: torch.Tensor | None = None
    can_run_cuda_graph: bool = False

    @property
    def final(self):
        return self.end == self.turn.length

    @property
    def padded_end(self):
        return self.start + self.k * WIDTH

    def retire(self) -> int | None:
        # The result queue has completed the forward's ordinary copy event.
        assert self.turn.retired == self.start
        self.turn.retired = self.end
        if self.final and not self.turn.aborted:
            return int(self.token_cpu[0])
        return None

    def target_view(self, batch: ScheduleBatch) -> ScheduleBatch:
        """Only ForwardBatch sees the extra groups. The request list stays live-only."""
        assert self.bs == len(batch.seq_lens)
        view = copy.copy(batch)
        view.forward_mode = ForwardMode.TARGET_VERIFY
        view.is_prefill_only = False
        device = batch.seq_lens.device
        slot = self.turn.slot
        starts = range(self.start, self.padded_end, WIDTH)
        ids = self.turn.req.origin_input_ids[self.start : self.end]
        # One pinned transfer for the prompt. Live proposal producers fill the head.
        host = torch.tensor(
            [*starts, *([slot] * self.k), *ids, *([0] * (self.padded_end - self.end))],
            dtype=torch.long,
            pin_memory=device.type == "cuda",
        )
        lengths, rows, tokens = host.to(device, non_blocking=True).split(
            [self.k, self.k, self.k * WIDTH]
        )
        view.seq_lens = torch.cat((batch.seq_lens, lengths.to(batch.seq_lens.dtype)))
        view.req_pool_indices = torch.cat((batch.req_pool_indices, rows))
        if batch.req_pool_indices_cpu is not None:
            view.req_pool_indices_cpu = torch.cat(
                (batch.req_pool_indices_cpu, host[self.k : 2 * self.k])
            )
        if batch.seq_lens_cpu is not None:
            view.seq_lens_cpu = torch.cat((batch.seq_lens_cpu, host[: self.k]))
        view.seq_lens_sum = (
            None if batch.seq_lens_sum is None else batch.seq_lens_sum + sum(starts)
        )
        view.orig_seq_lens = None
        view.max_seq_len_host = self.padded_end
        view.input_ids = tokens.new_empty((self.bs + self.k, WIDTH))
        view.input_ids[self.bs :].copy_(tokens.view(self.k, WIDTH))
        return view

    def split(self, output):
        """Take views before commit projection or any in-place verifier edits."""
        cut = self.bs * WIDTH
        stop = cut + self.end - self.start
        hidden = output.hidden_states[cut:stop]
        last = output.next_token_logits[stop - 1 : stop] if self.final else None
        output.hidden_states = output.hidden_states[:cut]
        output.next_token_logits = output.next_token_logits[:cut]
        return hidden, last

    def consume(self, worker, view, window, result):
        self.can_run_cuda_graph = result.can_run_cuda_graph
        output = result.logits_output
        hidden, last = self.split(output)
        positions = window.positions_2d[self.bs :].reshape(-1)[: self.end - self.start]
        slots = view.req_pool_indices[self.bs : self.bs + 1]
        with worker._draft_context():
            ring = worker.draft_kv_ring
            if self.start == self.turn.loan.cached:
                ring.start_local_prompt(
                    self.turn.slot,
                    self.start,
                    worker.model_runner.req_to_token_pool.req_generation,
                )
            locs = ring.extend_locs(
                req_pool_indices=slots,
                positions=positions,
                extend_lens=torch.full_like(slots, len(positions)),
                seq_ends=torch.full_like(slots, self.end),
            )
            worker._kv_injector.inject_target_hidden(
                target_hidden=hidden, cache_loc=locs, positions=positions
            )
        if last is not None:
            self._sample(worker, slots, last, output.next_token_logits_vocab_shard)

    def _sample(self, worker, slots, logits, shard):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
        from sglang.srt.speculative.sharded_verify import gather_full_logits
        from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

        if shard is not None:
            logits = gather_full_logits(logits, shard, worker._vocab_shard_verify.group)
        if self.turn.capture_logits:
            self.last_logits = logits.clone()
        runner = worker.target_worker.model_runner
        req = self.turn.req
        rows = runner.sampling_params_pool.gather(
            slots, torch.tensor([self.turn.slot], device="cpu")
        )
        info = SamplingBatchInfo(
            vocab_size=runner.model_config.vocab_size, device=runner.device
        )
        info.set_step_state([req], rows, num_prefill_rows=1)
        sample = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=None,
            req_pool_indices=slots,
            seq_lens=torch.full_like(slots, self.end),
            out_cache_loc=None,
            seq_lens_sum=self.end,
            sampling_info=info,
        )
        token = runner.sample(LogitsProcessorOutput(next_token_logits=logits), sample)
        worker._tp_sync.sync(SpecTpSyncSite.DSPARK_TARGET, token)
        self.token_cpu = torch.empty_like(token, device="cpu", pin_memory=token.is_cuda)
        self.token_cpu.copy_(token, non_blocking=True)
