import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")

_TRITON_OK = torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@unittest.skipUnless(_TRITON_OK, "needs CUDA or TRITON_INTERPRET=1")
class TestUniformVerifyWindowExtras(unittest.TestCase):
    """The one-launch verify window matches the separate positions add,
    cache-loc gather and anchor copy bit for bit."""

    def _run(self, *, bs, width, page_size, extras):
        from sglang.kernels.ops.speculative.cache_locs import (
            assign_extend_cache_locs_uniform,
        )

        dev = _device()
        g = torch.Generator().manual_seed(bs * 100 + width)
        pool_len, num_pages = 256, 64
        req_to_token = torch.randint(
            0, num_pages * page_size, (bs + 3, pool_len), generator=g
        ).to(dev)
        req_pool_indices = torch.randperm(bs + 3, generator=g)[:bs].to(dev)
        seq_lens = torch.randint(0, pool_len - width, (bs,), generator=g).to(dev)
        full_v2p = torch.randperm(num_pages, generator=g).to(dev)
        swa_v2p = torch.randperm(num_pages, generator=g).to(dev)
        out = torch.empty(bs * width, dtype=torch.int64, device=dev)
        full_out = torch.empty_like(out)
        swa_out = torch.empty_like(out)
        positions = torch.full((bs, width), -7, dtype=torch.int64, device=dev)
        anchor = torch.full((bs, width + 2), -9, dtype=torch.int64, device=dev)
        bonus = torch.randint(0, 1000, (bs,), generator=g).to(dev)
        kw = (
            dict(
                positions_out=positions,
                anchor_src=bonus,
                anchor_out=anchor,
                anchor_stride=anchor.stride(0),
            )
            if extras
            else {}
        )
        assign_extend_cache_locs_uniform[(bs,)](
            req_pool_indices,
            req_to_token,
            seq_lens,
            out,
            pool_len,
            width,
            full_v2p=full_v2p,
            swa_v2p=swa_v2p,
            full_out=full_out,
            swa_out=swa_out,
            PAGE_SIZE=page_size,
            num_v_pages=num_pages,
            num_swa_pages=num_pages,
            **kw,
        )
        return dict(
            out=out,
            full_out=full_out,
            swa_out=swa_out,
            positions=positions,
            anchor=anchor,
            bonus=bonus,
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            req_to_token=req_to_token,
        )

    def test_matches_separate_ops(self):
        for bs, width in ((1, 6), (5, 7), (64, 9)):
            for page_size in (1, 64):
                with self.subTest(bs=bs, width=width, page_size=page_size):
                    base = self._run(
                        bs=bs, width=width, page_size=page_size, extras=False
                    )
                    got = self._run(
                        bs=bs, width=width, page_size=page_size, extras=True
                    )
                    for k in ("out", "full_out", "swa_out"):
                        self.assertTrue(torch.equal(base[k], got[k]), k)
                    cols = torch.arange(width, device=got["seq_lens"].device)
                    ref_pos = got["seq_lens"].to(torch.int64).unsqueeze(1) + cols
                    self.assertTrue(torch.equal(got["positions"], ref_pos))
                    ref_loc = got["req_to_token"][
                        got["req_pool_indices"].unsqueeze(1), ref_pos
                    ].reshape(-1)
                    self.assertTrue(torch.equal(got["out"], ref_loc))
                    self.assertTrue(torch.equal(got["anchor"][:, 0], got["bonus"]))
                    self.assertTrue(bool((got["anchor"][:, 1:] == -9).all()))


class TestShortTurn(CustomTestCase):
    def _turn(self, n):
        from sglang.srt.speculative.dspark_short_turn import AllocatorStub, ShortTurn

        req = SimpleNamespace(
            kv=SimpleNamespace(req_pool_idx=96),
            prefix_len=640,
            origin_input_ids=list(range(1, 641 + n)),
        )
        return ShortTurn(req, AllocatorStub().offer(req))

    def _batch(self, bs):
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode

        return ScheduleBatch(
            reqs=[SimpleNamespace(seqlen=128, inflight_steps=0) for _ in range(bs)],
            device="cpu",
            forward_mode=ForwardMode.DECODE if bs else ForwardMode.IDLE,
            seq_lens=torch.full((bs,), 128),
            seq_lens_cpu=torch.full((bs,), 128),
            req_pool_indices=torch.arange(1, bs + 1),
            req_pool_indices_cpu=torch.arange(1, bs + 1),
            seq_lens_sum=bs * 128,
        )

    def test_layout_and_split(self):
        for bs, expected_steps in (
            (0, [1, 1, 2, 3, 3]),
            (48, [2, 2, 4, 6, 6]),
            (95, [64, 65, 155, 256, 256]),
        ):
            batch = self._batch(bs)
            for n, steps in zip((512, 513, 1240, 2047, 2048), expected_steps):
                turn = self._turn(n)
                ids = []
                for _ in range(steps):
                    step = turn.submit(bs)
                    view = step.target_view(batch)
                    self.assertEqual(len(view.seq_lens), bs + step.k)
                    self.assertEqual(view.batch_size(), bs)
                    self.assertEqual(batch.seq_lens.tolist(), [128] * bs)
                    self.assertEqual(view.req_pool_indices[bs:].tolist(), [96] * step.k)
                    self.assertEqual(view.seq_lens_cpu.tolist(), view.seq_lens.tolist())
                    self.assertEqual(view.seq_lens_sum, int(view.seq_lens.sum()))
                    self.assertEqual(view.max_seq_len_host, step.padded_end)
                    self.assertTrue(view.forward_mode.is_target_verify())
                    ids.extend(view.input_ids[bs:].flatten().tolist())
                    real = step.end - step.start
                    rows = torch.arange(view.input_ids.numel()).view(-1, 1)
                    out = SimpleNamespace(
                        next_token_logits=rows, hidden_states=rows + 1
                    )
                    hidden, last = step.split(out)
                    self.assertEqual(out.next_token_logits.shape[0], bs * 8)
                    self.assertEqual(out.hidden_states.shape[0], bs * 8)
                    self.assertEqual(hidden.shape[0], real)
                    self.assertEqual(hidden[0].item(), bs * 8 + 1)
                    if step.final:
                        self.assertEqual(last.item(), bs * 8 + real - 1)
                        step.token_cpu = torch.tensor([23])
                    else:
                        self.assertIsNone(last)
                    self.assertEqual(step.retire(), 23 if step.final else None)
                self.assertEqual(turn.retired, 640 + n)
                self.assertEqual(turn.groups(bs), 0)
                self.assertEqual(ids, list(range(641, 641 + n)) + [0] * (-n % 8))

    def test_replay_bound_covers_both_parts(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.speculative.dflash_info import DFlashVerifyInput

        runner = SimpleNamespace(decode_cuda_graph_runner=None)
        for live_len in (128, 150016):
            batch = self._batch(1)
            batch.reqs[0].seqlen = live_len
            step = batch.short_turn = self._turn(513).submit(1)
            view = step.target_view(batch)
            verify = DFlashVerifyInput(view.input_ids.flatten(), None, 8)
            with (
                patch(
                    "sglang.srt.speculative.spec_utils.prepare_mamba_track_for_verify"
                ),
                patch.object(ForwardBatch, "init_new"),
            ):
                verify.prepare_for_verify(
                    view, SimpleNamespace(model_runner=runner), defer_metadata_init=True
                )
            self.assertEqual(view.max_seq_len_host, max(live_len + 8, 1160))

    def test_slot_generation_and_last_page_slack(self):
        from sglang.srt.disaggregation.decode import DecodePreallocQueue
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        loan = self._turn(513).loan
        loan.generation = 3
        loan.req.time_stats = SimpleNamespace(
            set_decode_transfer_queue_entry_time=lambda now: None,
            set_wait_queue_entry_time=lambda now: None,
        )
        table = torch.zeros(97, 1216, dtype=torch.long)
        table[96, 1152] = 64
        swa = torch.zeros(128, dtype=torch.long)
        swa[64] = 192
        pool = queue.req_to_token_pool = SimpleNamespace(
            req_to_token=table,
            device="cpu",
            write=table.__setitem__,
            req_generation=torch.zeros(97, dtype=torch.long),
        )
        queue.token_to_kv_pool_allocator = SimpleNamespace(
            translate_loc_from_full_to_swa=swa.__getitem__,
            set_full_to_swa_mapping=swa.__setitem__,
        )
        queue._start_short_turn(loan)
        self.assertEqual(table[96, 1152:1161].tolist(), [*range(64, 72), 0])
        self.assertEqual(swa[64:73].tolist(), [*range(192, 200), 0])
        batch = self._batch(0)
        batch.short_turn = queue.short_turn.submit(0)
        pool.req_generation[96] = 4
        worker = SimpleNamespace(model_runner=SimpleNamespace(req_to_token_pool=pool))
        with self.assertRaisesRegex(RuntimeError, "no longer owns"):
            DSparkWorkerV2._short_turn_window(worker, batch, None)

    def test_verify_pages_and_causal_window(self):
        from sglang.kernels.ops.speculative import cache_locs
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
        from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        # A non-contiguous prefix and separate physical tables for FA and SWA.
        runner = RunnerIds.__new__(RunnerIds)
        runner.page_size, runner.device = 64, "cpu"
        runner._rows = torch.arange(96)
        runner._role_sub_pools = {}
        pages = torch.arange(48, 0, -1)
        row = (pages[:, None] * 64 + torch.arange(64)).flatten()
        runner.req_to_token = row.repeat(97, 1)
        runner._spaces = {}
        for i, kind in enumerate((IdSpaceKind.FULL, IdSpaceKind.SLIDING_WINDOW)):
            table = torch.arange(49) + (i + 1) * 100
            runner._spaces[kind] = IdSpace(
                key=kind,
                read_v2p=table,
                write=lambda ids, t=table: t[ids // 64] * 64 + ids % 64,
            )
        worker = SimpleNamespace(
            device="cpu",
            model_runner=SimpleNamespace(
                runner_ids=runner,
                req_to_token_pool=SimpleNamespace(
                    req_generation=torch.zeros(97, dtype=torch.long)
                ),
            ),
            verify_num_draft_tokens=8,
            _block_pos_offsets=torch.arange(8),
        )

        # The CPU-only installation has no compiled sgl_kernel gather.
        def gather(req_pool_indices, req_to_token, start_offset, **kwargs):
            cols = start_offset[:, None] + torch.arange(8)
            return req_to_token[req_pool_indices[:, None], cols].flatten()

        turn = self._turn(513)
        for bs in (48, 0):
            batch = self._batch(bs)
            step = batch.short_turn = turn.submit(bs)
            with (
                patch.object(cache_locs, "_is_cuda", True)
                if os.environ.get("TRITON_INTERPRET") == "1"
                else patch.object(
                    cache_locs, "assign_extend_cache_locs_uniform_func", gather
                )
            ):
                view, window = DSparkWorkerV2._short_turn_window(worker, batch, None)
            plan = window.iteration_ids
            pos = window.positions_2d[bs:]
            absolute = torch.arange(step.start, step.padded_end)
            self.assertEqual(pos.flatten().tolist(), absolute.tolist())
            self.assertEqual(
                window.verify_cache_loc[8 * bs :].tolist(), row[absolute].tolist()
            )
            draft = window.draft_prefix(batch, runner)
            self.assertEqual(draft.positions_2d.shape, (bs, 8))
            self.assertEqual(draft.iteration_ids.req_pool_indices.numel(), bs)
            for kind, space in runner._spaces.items():
                writes = plan.write_ids(runner, kind=kind)[bs * 8 :]
                reads = plan.read_table(kind=kind, rows=96).ids
                for j, group in enumerate(pos):
                    end = int(group[-1]) + 1
                    npages = (end + 63) // 64
                    self.assertEqual(
                        reads[bs + j, :npages].tolist(),
                        space.read_v2p[pages[:npages]].tolist(),
                    )
                    self.assertFalse(reads[bs + j, npages:].any())
                    physical = reads[bs + j, group // 64] * 64 + group % 64
                    self.assertEqual(
                        physical.tolist(), writes[j * 8 : j * 8 + 8].tolist()
                    )
                self.assertFalse(reads[bs + step.k :].any())

            # Fixed-width bottom-right causal alignment against one contiguous extend.
            keys = torch.arange(step.padded_end)
            ends = view.seq_lens[bs:, None] + 8
            boundary = (ends - torch.arange(8, 0, -1)).reshape(-1, 1)
            for width in (512, step.padded_end):
                mask = (keys <= boundary) & (keys > boundary - width)
                ref = (absolute[:, None] - keys).ge(0) & (absolute[:, None] - keys).lt(
                    width
                )
                self.assertTrue(torch.equal(mask, ref))
                self.assertFalse(mask[: step.end - step.start, step.end :].any())

    def test_drain_injects_only_real_rows_and_samples_last(self):
        from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
        from sglang.srt.sampling.sampling_params_pool import SamplingRows
        from sglang.srt.speculative.dspark_components.dspark_draft_tail_ring import (
            DSparkDraftValidFromRing,
        )
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        ring = DSparkDraftValidFromRing(
            rows_per_req=2176,
            dcp_size=1,
            req_to_token_rows=97,
            device="cpu",
            window_left=2047,
            dcp_rank=0,
            page_size=64,
            pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
        )
        ring.reset_floor(95, 320)
        ring.set_valid_from(96, 1024, 512)
        turn = self._turn(513)
        turn.req.grammar = turn.req.custom_logit_processor = None
        turn.req.return_sampling_mask = False
        turn.capture_logits = True
        batch = self._batch(0)
        step = batch.short_turn = turn.submit(0)
        worker = DSparkWorkerV2.__new__(DSparkWorkerV2)
        worker.device = "cpu"
        worker._draft_is_moe = False
        worker._observers = SimpleNamespace(note_idle_decode_step=lambda: None)
        worker.verify_num_draft_tokens = 8
        worker.draft_kv_ring = ring
        worker._draft_context = nullcontext
        view = step.target_view(batch)
        pos = view.seq_lens[:, None] + torch.arange(8)
        worker._short_turn_window = lambda *a: (view, SimpleNamespace(positions_2d=pos))
        ids = view.input_ids.flatten()
        # The last true row chooses 1, all seven padding rows choose 0.
        logits = torch.stack((ids.eq(0), ids.ne(0)), dim=1).float()
        shard = SimpleNamespace(vocab_size=2)
        output = SimpleNamespace(
            hidden_states=ids[:, None],
            next_token_logits=logits[:, :1],
            next_token_logits_vocab_shard=shard,
        )

        def gather(out, local):
            self.assertEqual(local.numel(), 1)
            out.copy_(torch.tensor([local[0], 1 - local[0], 2, 2]))

        worker._vocab_shard_verify = SimpleNamespace(
            group=SimpleNamespace(world_size=4, all_gather_into_tensor=gather)
        )
        worker._verify_executor = SimpleNamespace(
            run_non_compact=lambda **kw: SimpleNamespace(
                can_run_cuda_graph=True, logits_output=output
            )
        )
        written = {}
        worker._kv_injector = SimpleNamespace(
            inject_target_hidden=lambda **kw: written.update(kw)
        )
        info = SamplingBatchInfo.greedy(1, vocab_size=2, device="cpu")
        rows = SamplingRows(*(getattr(info, field) for field in SamplingRows._fields))

        def sample(out, forward):
            self.assertTrue(forward.forward_mode.is_extend_without_speculative())
            self.assertEqual(forward.seq_lens.tolist(), [1153])
            self.assertEqual(forward.req_pool_indices.tolist(), [96])
            return out.next_token_logits.argmax(dim=-1)

        worker.model_runner = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(req_generation=torch.arange(97)),
            sampling_params_pool=SimpleNamespace(gather=lambda *a: rows),
            model_config=SimpleNamespace(vocab_size=2),
            device="cpu",
            sample=sample,
        )
        worker._target_worker = SimpleNamespace(model_runner=worker.model_runner)
        worker._tp_sync = SimpleNamespace(sync=lambda site, ids: ids)
        with (
            patch(
                "sglang.srt.speculative.dspark_components.dspark_worker_v2.get_parallel",
                return_value=SimpleNamespace(attn_dp_enabled=True),
            ),
            patch("sglang.srt.sampling.sampling_batch_info.get_exec"),
        ):
            result = worker._forward_decode(batch, on_publish=None)
        self.assertEqual(result.accept_lens.numel(), 0)
        self.assertIs(output.next_token_logits_vocab_shard, shard)
        self.assertEqual(step.retire(), 1)
        self.assertEqual(step.last_logits.tolist(), [[0, 1]])
        self.assertEqual(
            written["target_hidden"].flatten().tolist(), list(range(641, 1154))
        )
        self.assertEqual(written["positions"].tolist(), list(range(640, 1153)))
        start = 64 + 96 * 2176
        self.assertEqual(written["cache_loc"].tolist(), list(range(start, start + 513)))
        self.assertEqual(ring.min_pos[95:].tolist(), [320, 640])
        self.assertEqual(int(ring._page_shift[96]), 0)
        self.assertEqual(int(ring._floor_generation[96]), 96)

    def test_abort_drains_launched_rows(self):
        from sglang.srt.disaggregation.decode import DecodePreallocQueue
        from sglang.srt.managers.req import ReqKvInfo
        from sglang.srt.speculative.dspark_short_turn import AllocatorStub

        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        turn = queue.short_turn = self._turn(1240)
        freed = []
        queue.scheduler = SimpleNamespace(
            request_retirer=SimpleNamespace(abort=freed.append)
        )
        queue.short_turn_api = AllocatorStub(scheduler=queue.scheduler)
        turn.req.kv = ReqKvInfo(req_pool_idx=96)
        turn.req.kv.allocate_prealloc(turn.length)
        batch = self._batch(48)
        batch.short_turn = turn.submit(48)
        turn.retire_step = queue.retire_short_turn
        batch.add_inflight_step()
        first = batch.copy()
        batch.short_turn = turn.submit(48)
        batch.add_inflight_step()
        turn.aborted = True
        self.assertEqual(turn.groups(48), 0)
        first.drop_inflight_step()
        self.assertFalse(turn.loan.closed)
        self.assertFalse(freed)
        batch.drop_inflight_step()
        self.assertEqual(turn.retired, 640 + 768)
        self.assertTrue(turn.loan.closed)
        self.assertIsNone(queue.short_turn)
        self.assertEqual(freed, [turn.req])

    def test_target_counts_scaled_once(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.speculative.dflash_info import DFlashVerifyInput

        batch = self._batch(48)
        batch.global_num_tokens = batch.global_num_tokens_for_logprob = [48, 0]
        batch.short_turn_target_counts = [96, 17]
        fb = SimpleNamespace(spec_info=DFlashVerifyInput(None, None, 8))
        ForwardBatch.init_mlp_sync_metadata(fb, batch, "cpu")
        self.assertEqual(fb.original_global_num_tokens_cpu, [96, 17])
        self.assertEqual(fb.global_num_tokens_gpu.tolist(), [768, 136])
        self.assertEqual(fb.global_num_tokens_for_logprob_cpu, [768, 136])
        self.assertEqual(batch.global_num_tokens, [48, 0])


class TestDraftSamplerVerifyIds(unittest.TestCase):
    """The folded draft tail writes [anchor | draft tokens], as the eager concat."""

    def test_tail_writes_verify_ids(self):
        from sglang.srt.speculative.dspark_components.dspark_draft import DraftParams
        from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
            DsparkDraftSampler,
        )

        bs, gamma, max_bs, hidden = 3, 4, 5, 8
        s = DsparkDraftSampler.__new__(DsparkDraftSampler)
        s.gamma, s.max_bs = gamma, max_bs
        s.sample_from_anchor, s.query_token_num = True, gamma
        s.out = torch.zeros(max_bs * gamma, dtype=torch.int64)
        s.verify_ids = torch.full((max_bs, gamma + 1), -1, dtype=torch.int64)
        s.confidence_out = None
        s.acceptance_estimator = None
        s.sampling_params_table = SimpleNamespace(
            temperatures=lambda slots: torch.ones(slots.shape[0]),
            top_ks=lambda slots: torch.ones(slots.shape[0], dtype=torch.int32),
        )
        s._force_greedy = SimpleNamespace(flag=torch.zeros(1, dtype=torch.bool))
        s.params = DraftParams(
            temperatures=torch.ones(max_bs),
            greedy_mask=torch.ones(max_bs, dtype=torch.bool),
            step_temperatures=torch.zeros(max_bs),
        )
        draft = torch.arange(bs * gamma, dtype=torch.int64).view(bs, gamma) + 100

        def step(model_hidden, anchor):
            s.out[: bs * gamma].copy_(draft.reshape(-1))
            return draft, None

        s._draft_strategy = SimpleNamespace(
            run=lambda **kw: step(kw["model_hidden"], kw["anchor_tokens"])
        )
        input_ids = torch.arange(bs * gamma, dtype=torch.int64) * 3
        s(
            torch.zeros(bs * gamma, hidden),
            input_ids,
            torch.zeros(bs, dtype=torch.int64),
        )
        anchor = input_ids.view(bs, gamma)[:, :1]
        self.assertTrue(
            torch.equal(s.verify_ids[:bs], torch.cat([anchor, draft], dim=1))
        )
        self.assertTrue(bool((s.verify_ids[bs:] == -1).all()))


class TestInGraphBlockAcceptLens(unittest.TestCase):
    """The in-graph accept's block_accept_lens equals the worker's eager
    commit_lens + cap_trim_lens."""

    def test_matches_eager_sum(self):
        from sglang.srt.sampling.verify_accept import ChainAccept
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            build_chain_accept,
        )
        from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

        bs, gamma = 4, 5
        tp_sync = type("S", (), {"sync": lambda self, site, t: None})()
        kw = dict(
            correct_len=torch.tensor([0, 2, 5, 3]),
            bonus=torch.tensor([7, 8, 9, 10]),
            cap_trim_lens=torch.tensor([0, 1, 0, 2], dtype=torch.int32),
            prefix_lens=torch.tensor([10, 20, 30, 40]),
            draft_tokens=torch.arange(bs * gamma).view(bs, gamma),
            gamma=gamma,
            verify_num_draft_tokens=gamma + 1,
            tp_sync=tp_sync,
            sync_site=list(SpecTpSyncSite)[0],
        )
        eager = build_chain_accept(**kw)
        out = ChainAccept(
            correct_len=torch.zeros(bs, dtype=torch.int64),
            bonus=torch.zeros(bs, dtype=torch.int64),
            cap_trim_lens=torch.zeros(bs, dtype=torch.int32),
            commit_lens=torch.zeros(bs, dtype=torch.int32),
            new_seq_lens=torch.zeros(bs, dtype=torch.int64),
            out_tokens=torch.zeros(bs, gamma + 1, dtype=torch.int64),
        )
        block = torch.full((bs,), -1, dtype=torch.int32)
        build_chain_accept(**kw, out=out, block_accept_lens_out=block)
        expected = eager.commit_lens + eager.cap_trim_lens
        self.assertTrue(torch.equal(block, expected.to(torch.int32)))


if __name__ == "__main__":
    unittest.main()
