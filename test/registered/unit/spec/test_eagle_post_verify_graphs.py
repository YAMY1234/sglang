"""SGLang's post-verify graphs (SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH).

On CPU: the switch alone turns them on for every verify of a setup they can run,
only batches a graph can reproduce take them, a KV pool with c128 draft states never
reaches them, and with them on the graphs and the eager verify draw the forced
acceptance lengths from one rank-identical stream; without them the eager verify
draws from the global CPU RNG as before. On a GPU, at batch sizes up to 64:
every round's outputs, eager warm-ups and graph replays alike, must equal bitwise
what SGLang's eager sampling gives on the same inputs, greedy and with forced
acceptance, and stay unchanged through the next round; rounds that run eagerly in
between draw from the same forced-length generator. With SGLANG_Q35MF_FUSED_ACCEPT,
eagle_sample's chain tail (greedy check, injected acceptance, accept lengths) must
leave every output bitwise as the unfused tail does, greedy, compact top-k and dense
sampled, at batch sizes up to 64, and the graphs must still match eager sampling."""

import importlib.util
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.speculative.eagle import prepare_verify_commit_outputs
from sglang.srt.environ import envs
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_parallel, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import (
    eagle_post_verify_graphs,
    eagle_utils,
    eagle_worker_common,
    eagle_worker_v2,
    spec_utils,
)
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.eagle_post_verify_graphs import (
    EaglePostVerifyGraphs,
    simulated_acc_len_generator,
)
from sglang.srt.speculative.perfll_step2 import (
    DraftExtendInputs,
    make_draft_extend_inputs,
)
from sglang.srt.speculative.eagle_utils import compact_verify_max_top_k, eagle_sample
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

TOKENS = 7
VOCAB = 257
BATCH_SIZES = (1, 3, 16, 64)
FUSED_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64)
# FlashInfer's top-k reads each logits row in 16-byte vectors
SAMPLED_VOCAB = 512
TOP_K = 20
# eager warm-ups, the capture of each slot, then replays of both slots
ROUNDS = 2 * eagle_post_verify_graphs._NUM_WARMUP + 4


def _target_worker():
    return SimpleNamespace(
        model_runner=SimpleNamespace(watermark_state=None),
        random_seed=11,
        device="cpu",
    )


def _worker(*, switch, cuda=True, topk=1, dp_attention=False):
    """An EAGLE worker after init_attention_backends, with
    SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH set to switch, on a CUDA host with a
    chain draft and no DP attention unless the arguments say otherwise."""
    worker = eagle_worker_v2.EAGLEWorkerV2.__new__(eagle_worker_v2.EAGLEWorkerV2)
    worker.__dict__.update(
        topk=topk,
        _target_worker=_target_worker(),
        _draft_worker=SimpleNamespace(init_attention_backends=lambda: None),
        # the rest of what verify hands run_eagle_verify
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        plan_stream=None,
        plan_stream_ctx=None,
        speculative_num_draft_tokens=7,
        device="cpu",
    )
    parallel = SimpleNamespace(attn_dp_enabled=dp_attention)
    with (
        envs.SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH.override(switch),
        patch.object(eagle_worker_v2, "_is_cuda", cuda),
        patch.object(eagle_worker_v2, "get_parallel", return_value=parallel),
    ):
        worker.init_attention_backends()
    return worker


def _verify_kwargs(worker):
    """What the worker's verify hands run_eagle_verify."""
    with patch.object(eagle_worker_v2, "run_eagle_verify") as run_eagle_verify:
        worker.verify(batch=None)
    return run_eagle_verify.call_args.kwargs


def _eager_length(generator):
    """The forced acceptance length SGLang's eager verify draws for one round."""
    correct = torch.zeros(1, dtype=torch.int32)
    spec_utils.generate_simulated_accept_index(
        accept_index=torch.zeros((1, 7), dtype=torch.int32),
        predict=torch.zeros(7, dtype=torch.int32),
        num_correct_drafts=correct,
        candidates=None,
        target_predict=None,
        bs=1,
        spec_steps=6,
        simulate_acc_len=4.8,
        simulate_acc_method="match-expected",
        simulate_acc_token_mode="fixed",
        generator=generator,
    )
    return int(correct) + 1


@contextmanager
def _graph_capture(stream):
    # one rank: nothing collective to set up for the capture
    yield SimpleNamespace(stream=stream)


def _round(bs, generator, vocab=VOCAB):
    """A chain verify round whose drafts follow the target's argmax for a random
    prefix of each request."""
    logits = torch.randn(bs * TOKENS, vocab, device="cuda", generator=generator)
    target = logits.argmax(-1).view(bs, TOKENS)
    drafts = torch.randint(0, vocab, (bs, TOKENS), device="cuda", generator=generator)
    keep = torch.randint(0, TOKENS, (bs, 1), device="cuda", generator=generator)
    cols = torch.arange(TOKENS - 1, device="cuda")
    drafts[:, 1:] = torch.where(cols < keep, target[:, :-1], drafts[:, 1:])
    next_token = torch.arange(1, TOKENS + 1, device="cuda")
    next_token[-1] = -1
    verify_input = SimpleNamespace(
        topk=1,
        tree_topk=1,
        draft_probs=None,
        draft_token=drafts.flatten(),
        draft_token_num=TOKENS,
        max_tree_depth=TOKENS,
        retrieve_index=torch.arange(bs * TOKENS, device="cuda").view(bs, TOKENS),
        retrieve_next_token=next_token.expand(bs, TOKENS).contiguous(),
        retrieve_next_sibling=torch.full((bs, TOKENS), -1, device="cuda"),
        prepared_out_cache_loc=None,
    )
    batch = SimpleNamespace(
        device="cuda",
        forward_mode=ForwardMode.TARGET_VERIFY,
        seq_lens=torch.randint(16, 512, (bs,), device="cuda", generator=generator),
        req_pool_indices=torch.randperm(bs, device="cuda", generator=generator),
        sampling_info=SimpleNamespace(
            is_all_greedy=True,
            need_top_k_sampling=False,
            need_top_p_sampling=False,
            need_min_p_sampling=False,
            acc_additive_penalties=None,
            acc_scaling_penalties=None,
            logit_bias=None,
            sampling_seed=None,
            has_watermark_candidates=False,
            temperatures=None,
            top_ks=None,
            top_ps=None,
        ),
        has_grammar=False,
        hisparse_coordinator=None,
        mamba_track_indices=None,
        tree_cache=SimpleNamespace(page_size=64),
        return_logprob=False,
    )
    return batch, verify_input, logits


def _eager(batch, verify_input, logits, sim_rng):
    predict, accept_lens, accept_index = eagle_sample(
        verify_input,
        batch,
        SimpleNamespace(next_token_logits=logits.clone(), next_token_topk_ids=None),
        simulated_acc_len_rng=sim_rng,
    )
    new_seq_lens, bonus_tokens, _, _ = prepare_verify_commit_outputs(
        predict, accept_index, accept_lens, batch.seq_lens, num_draft_tokens=TOKENS
    )
    return predict, accept_lens, accept_index, new_seq_lens, bonus_tokens


class TestPostVerifyGraphs(CustomTestCase):
    def test_the_switch_turns_the_post_verify_graphs_on_for_every_verify(self):
        """Off, the default, the verify samples and commits eagerly as before; on,
        every verify hands its batch to SGLang's post-verify graphs. A setup they
        cannot run keeps them off, and the forced lengths on the global RNG: no CUDA,
        a tree draft, or DP attention, whose ranks would capture at different times."""
        off = _worker(switch=False)
        self.assertIsNone(off._post_verify_graphs)
        self.assertIsNone(_verify_kwargs(off)["post_verify_graphs"])
        on = _worker(switch=True)
        self.assertIsInstance(on._post_verify_graphs, EaglePostVerifyGraphs)
        self.assertIs(_verify_kwargs(on)["post_verify_graphs"], on._post_verify_graphs)
        for setup in (dict(cuda=False), dict(topk=2), dict(dp_attention=True)):
            with self.subTest(**setup):
                worker = _worker(switch=True, **setup)
                self.assertIsNone(worker._post_verify_graphs)
                self.assertIsNone(worker._simulated_acc_len_rng)

    def test_a_kv_pool_that_clears_c128_draft_states_keeps_the_eager_verify(self):
        """The post-verify graphs skip the eager verify's cleanup of rejected c128
        draft states (DeepSeek-V4), so a KV pool that has one never reaches them;
        any other pool hands the round to them."""

        class _EagerSample(Exception):
            pass

        for clears_c128 in (False, True):
            kvcache = (
                object.__new__(DeepSeekV4TokenToKVPool)
                if clears_c128
                else SimpleNamespace()
            )
            graphs = SimpleNamespace(run=MagicMock(return_value=None))
            batch = SimpleNamespace(
                spec_info=SimpleNamespace(),
                seq_lens=torch.zeros(1),
                input_ids=None,
                out_cache_loc=None,
                has_grammar=False,
            )
            target_worker = SimpleNamespace(
                forward_batch_generation=lambda **_: SimpleNamespace(
                    logits_output=SimpleNamespace(next_token_logits=torch.zeros(7, 8))
                ),
                model_runner=SimpleNamespace(
                    watermark_state=None,
                    attn_backend=SimpleNamespace(verify_mask=None),
                ),
            )
            with (
                self.subTest(clears_c128=clears_c128),
                patch.object(eagle_worker_common, "record_stream_for_v2_verify"),
                patch.object(eagle_worker_common, "record_stream_each"),
                patch.object(
                    eagle_worker_common,
                    "eagle_prepare_for_verify",
                    return_value=(SimpleNamespace(), True),
                ),
                patch.object(
                    eagle_worker_common, "eagle_sample", side_effect=_EagerSample
                ),
                self.assertRaises(_EagerSample),
            ):
                eagle_worker_common.run_eagle_verify(
                    batch,
                    target_worker=target_worker,
                    req_to_token_pool=None,
                    token_to_kv_pool_allocator=SimpleNamespace(
                        get_kvcache=lambda: kvcache
                    ),
                    plan_stream=None,
                    plan_stream_ctx=nullcontext(),
                    topk=1,
                    num_draft_tokens=7,
                    device="cpu",
                    metadata_ready_pre_pad=False,
                    finalize_tree_path=True,
                    post_verify_graphs=graphs,
                )
            self.assertEqual(graphs.run.called, not clears_c128)

    def test_only_batches_a_graph_can_replay_take_the_post_verify_graphs(self):
        """A batch whose sampling a captured graph cannot reproduce (grammar, penalties,
        seeds, ...) or whose verify ran eagerly must take SGLang's eager path."""
        graphs = EaglePostVerifyGraphs(
            target_worker=_target_worker(),
            simulated_acc_len_rng=simulated_acc_len_generator(0),
        )
        logits_output = SimpleNamespace(
            next_token_logits=torch.zeros((7, 8)), next_token_topk_ids=None
        )

        def key(can_run_cuda_graph=True, topk=1, **changes):
            info = dict(
                acc_additive_penalties=None,
                acc_scaling_penalties=None,
                logit_bias=None,
                sampling_seed=None,
                need_min_p_sampling=False,
                has_watermark_candidates=False,
                is_all_greedy=False,
                need_top_k_sampling=True,
                need_top_p_sampling=True,
            )
            fields = dict(has_grammar=False, hisparse_coordinator=None)
            for name, value in changes.items():
                (info if name in info else fields)[name] = value
            batch = SimpleNamespace(
                forward_mode=ForwardMode.TARGET_VERIFY,
                seq_lens=torch.zeros(1),
                sampling_info=SimpleNamespace(**info),
                mamba_track_indices=None,
                **fields,
            )
            verify_input = SimpleNamespace(
                topk=topk,
                draft_probs=None,
                draft_token_num=7,
                max_tree_depth=7,
                prepared_out_cache_loc=None,
            )
            return graphs._key(batch, verify_input, logits_output, can_run_cuda_graph)

        self.assertIsNotNone(key())
        for change in (
            dict(can_run_cuda_graph=False),
            dict(topk=2),
            dict(has_grammar=True),
            dict(hisparse_coordinator=object()),
            dict(acc_additive_penalties=torch.zeros(1)),
            dict(acc_scaling_penalties=torch.zeros(1)),
            dict(logit_bias=torch.zeros(1)),
            dict(sampling_seed=torch.zeros(1)),
            dict(need_min_p_sampling=True),
        ):
            with self.subTest(change=sorted(change)):
                self.assertIsNone(key(**change))

    def test_forced_lengths_are_one_stream_with_the_graphs_and_unchanged_without(self):
        """With the post-verify graphs on, they and the eager verify draw each round's
        forced length from the worker's one generator, seeded from the server seed:
        every rank forces the same lengths, whichever path each round took and
        whatever else used its global RNG. Without them the eager verify draws from
        the global CPU RNG exactly as before."""

        def lengths(paths, global_seed):
            worker = _worker(switch=True)
            rng = worker._simulated_acc_len_rng
            self.assertIs(_verify_kwargs(worker)["simulated_acc_len_rng"], rng)
            graphs = worker._post_verify_graphs._graphs
            # the draw a graph round makes, without its pinned ring on a CPU host
            graphs._sim_host = [torch.zeros(1, dtype=torch.int64) for _ in range(4)]
            graphs._sim_done = [None] * 4
            torch.manual_seed(global_seed)  # this rank's global RNG
            drawn = []
            for path in paths:
                torch.rand(3)  # other uses of the global RNG
                if path == "graph":
                    drawn.append(int(graphs._draw_sim_len(7)[0][0]))
                else:
                    drawn.append(_eager_length(rng))
            return drawn

        with (
            patch.object(spec_utils, "SIMULATE_ACC_LEN", 4.8),
            patch.object(spec_utils, "SIMULATE_ACC_METHOD", "match-expected"),
        ):
            all_graph = lengths(["graph"] * 48, global_seed=1)
            all_eager = lengths(["eager"] * 48, global_seed=2)
            mixed = lengths(["graph", "eager", "eager"] * 16, global_seed=3)
        self.assertEqual(set(all_graph), {4, 5})
        self.assertEqual(all_eager, all_graph)
        self.assertEqual(mixed, all_graph)
        server_seeded = simulated_acc_len_generator(11)
        self.assertEqual(all_graph, [_eager_length(server_seeded) for _ in range(48)])

        self.assertIsNone(
            _verify_kwargs(_worker(switch=False))["simulated_acc_len_rng"]
        )
        torch.manual_seed(3)
        drawn = [_eager_length(None) for _ in range(32)]
        state = torch.get_rng_state()
        torch.manual_seed(3)
        weight = 4.8 - 4
        probs = torch.tensor([1.0 - weight, weight])
        before = [4 + int(torch.multinomial(probs, num_samples=1)) for _ in range(32)]
        self.assertEqual(drawn, before)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_compact_top_k_sampling_takes_only_batches_of_finite_top_k(self):
        """With SGLANG_Q35MF_EDGE_SPARSE_VERIFY_SAMPLING a verify samples on the
        top-k support when every request has a finite top-k within the compact
        limit, in the post-verify graphs (keyed apart from the dense branch, whose
        sampling differs) and the eager verify alike; without it nothing changes."""

        def batch(*top_ks):
            reqs = [
                SimpleNamespace(sampling_params=SimpleNamespace(top_k=k))
                for k in top_ks
            ]
            return SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY, reqs=reqs)

        def verify_kwargs(verify_batch):
            worker = _worker(switch=True)
            with patch.object(eagle_worker_v2, "run_eagle_verify") as run:
                worker.verify(batch=verify_batch)
            kwargs = run.call_args.kwargs
            return kwargs["uno_target_max_top_k"], kwargs["sparse_bonus_argmax"]

        limit = SimpleNamespace(_SPARSE_TOP_K_LIMIT=128)
        with patch.dict("sys.modules", {"sglang.srt.speculative.uno_utils": limit}):
            with patch.object(eagle_utils, "_COMPACT_VERIFY_SAMPLING", True):
                self.assertEqual(compact_verify_max_top_k(batch(20, 64)), 64)
                for dense in ((20, 1 << 30), (20, 1), (129,), ()):
                    with self.subTest(top_ks=dense):
                        self.assertIsNone(compact_verify_max_top_k(batch(*dense)))
                self.assertEqual(verify_kwargs(batch(20)), (20, True))
            self.assertIsNone(compact_verify_max_top_k(batch(20, 64)))
            self.assertEqual(verify_kwargs(batch(20)), (None, False))

        graphs = EaglePostVerifyGraphs(
            target_worker=_target_worker(),
            simulated_acc_len_rng=simulated_acc_len_generator(0),
        )
        verify_batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.zeros(1),
            sampling_info=SimpleNamespace(
                acc_additive_penalties=None,
                acc_scaling_penalties=None,
                logit_bias=None,
                sampling_seed=None,
                need_min_p_sampling=False,
                has_watermark_candidates=False,
                is_all_greedy=False,
                need_top_k_sampling=True,
                need_top_p_sampling=False,
            ),
            mamba_track_indices=None,
            has_grammar=False,
            hisparse_coordinator=None,
        )
        verify_input = SimpleNamespace(
            topk=1,
            draft_probs=None,
            draft_token_num=7,
            max_tree_depth=7,
            prepared_out_cache_loc=None,
        )
        logits = SimpleNamespace(
            next_token_logits=torch.zeros((7, 8)), next_token_topk_ids=None
        )
        keys = {
            graphs._key(verify_batch, verify_input, logits, True, max_top_k)
            for max_top_k in (20, None)
        }
        self.assertEqual(len(keys), 2)

    def test_a_packed_verify_result_is_one_buffer_holding_the_stock_values(self):
        """With SGLANG_Q35MF_EDGE_PACKED_VERIFY_BCAST a sampled verify result goes to
        the TP group in one broadcast: predict, accept_index and num_correct_drafts
        must be views of one buffer, in order, starting from the values the
        unpacked tensors start from."""
        kw = dict(rows=14, bs=2, depth=7, device="cpu")
        stock = eagle_utils._verify_outputs(packed=False, **kw)
        *views, buffer = eagle_utils._verify_outputs(packed=True, **kw)
        self.assertIsNone(stock[3])
        for got, want in zip(views[:2], stock[:2]):
            self.assertTrue(torch.equal(got, want))
        offset = 0
        for view in views:
            self.assertEqual(view.data_ptr(), buffer.data_ptr() + 4 * offset)
            offset += view.numel()
        self.assertEqual(offset, buffer.numel())

    def test_one_launch_load_stages_what_the_per_dtype_copies_stage(self):
        """With SGLANG_Q35MF_MKH_N3C a round's inputs and its forced length go to
        one copy plan; without it, or when the plan refuses the layout, the
        per-dtype copies stage the same values."""
        inputs = {
            "draft_tokens": torch.arange(14),
            "seq_lens": torch.tensor([17, 40]),
            "temperatures": torch.rand(2, 1),
        }
        sim_len = torch.tensor([3])
        for plan_mode in ("off", "accepts", "refuses"):
            calls = []

            def plan(dsts, srcs, accepts=plan_mode == "accepts"):
                calls.append(len(dsts))
                for dst, src in zip(dsts, srcs) if accepts else ():
                    dst.copy_(src)
                return accepts

            staged = {name: torch.zeros_like(src) for name, src in inputs.items()}
            staged["sim_accept_len"] = torch.zeros(1, dtype=torch.int64)
            slot = SimpleNamespace(
                staged=staged, load_plan=None if plan_mode == "off" else plan
            )
            eagle_post_verify_graphs._PostVerifyGraphs._load(slot, inputs, sim_len)
            with self.subTest(plan=plan_mode):
                self.assertEqual(calls, [] if plan_mode == "off" else [4])
                for name, src in inputs.items():
                    self.assertTrue(torch.equal(staged[name], src), name)
                self.assertEqual(int(staged["sim_accept_len"]), 3)

    def test_lengths_taken_from_a_slot_outlive_the_next_round(self):
        """SGLANG_PERFLL_STEP5A_SEQ_LENS: a staged pass's batch.seq_lens is the previous round's
        new_seq_lens, a graph slot's output read through the whole next round. The slots
        alternate: round N's lengths are intact after round N+1 and rewritten only by round
        N+2, whose own input is round N+1's; a batch still holding round N's lengths at N+2
        is refused. CPU: a replay rewrites the slot's outputs in place, as a graph does."""
        graphs = _staged_length_graphs("cpu")
        with patch.object(torch.cuda, "stream", lambda stream: nullcontext()):
            _check_staged_lengths(self, graphs, device="cpu")

    def test_the_batch_cap_leaves_larger_sizes_to_the_runner(self):
        """SGLANG_PERFLL_RS_D1_MAX_BS: a post-verify graph writes the draft extend's inputs only
        for batch sizes up to the cap; larger ones keep the runner's copy and the eager publish."""
        buffers = SimpleNamespace(
            input_ids=torch.zeros(16 * TOKENS, dtype=torch.int64),
            seq_lens=torch.zeros(16, dtype=torch.int64),
            positions=torch.zeros(16 * TOKENS, dtype=torch.int64),
            mrope_positions=torch.zeros(3, 16 * TOKENS, dtype=torch.int64),
            out_cache_loc=torch.zeros(16 * TOKENS, dtype=torch.int64),
            req_pool_indices=torch.zeros(16, dtype=torch.int64),
            extend_seq_lens=torch.zeros(16, dtype=torch.int32),
            num_correct_drafts=torch.zeros(16, dtype=torch.int32),
            num_accept_tokens=torch.zeros(16, dtype=torch.int32),
            select_index=torch.zeros(16, dtype=torch.int64),
            mamba_track_indices=None,
            hidden_states=torch.zeros(16 * TOKENS, 8),
        )
        runner = SimpleNamespace(
            buffers=buffers, capture_bs=list(range(1, 17)), captured_req_width=TOKENS
        )
        for cap, served in ((0, (1, 4, 8, 16)), (4, (1, 4))):
            graphs = EaglePostVerifyGraphs(
                target_worker=_target_worker(), simulated_acc_len_rng=None
            )
            with envs.SGLANG_PERFLL_RS_D1_MAX_BS.override(cap):
                graphs.enable_rs_d1(
                    runner=runner,
                    req_to_token=torch.zeros(4, 64, dtype=torch.int32),
                    published_seq_lens=torch.zeros(4, dtype=torch.int64),
                )
            for bs in (1, 4, 8, 16):
                views = graphs._extend_inputs_for(
                    num_requests=bs,
                    width=TOKENS,
                    hidden=torch.zeros(bs * TOKENS, 8),
                    tracked=False,
                )
                with self.subTest(cap=cap, bs=bs):
                    self.assertEqual(views is not None, bs in served)


def _staged_length_graphs(device):
    """_PostVerifyGraphs whose body only moves the lengths (+3), and on a CPU host a capture
    that keeps the first outputs and rewrites them in place on each replay."""

    def body(slot):
        seq_lens = slot.staged["seq_lens"]
        # the output before a scratch the graph frees: in a pool both slots shared, the
        # other slot's capture would place its output in this scratch
        new_seq_lens = torch.empty_like(seq_lens)
        scratch = seq_lens * 5
        torch.add(seq_lens, 3, out=new_seq_lens)
        del scratch
        return (None, None, None, new_seq_lens, None, None, None)

    def commit(slot, outputs):
        # the side-stream graph needs some work of its own to capture
        slot.commit_ct.add_(1)

    graphs = eagle_post_verify_graphs._PostVerifyGraphs(
        body=body, commit=commit, sim_rng=None
    )
    if device == "cpu":

        def capture(slot):
            graphs._main_done = graphs._commit_done = MagicMock()
            graphs._side_stream = MagicMock()
            outputs = body(slot)

            def replay():
                outputs[3].copy_(body(slot)[3])

            slot.graph = SimpleNamespace(replay=replay)
            slot.commit_graph = SimpleNamespace(replay=lambda: None)
            slot.outputs = outputs

        graphs._capture = capture
    return graphs


def _check_staged_lengths(test, graphs, *, device):
    def run(seq_lens):
        inputs = {
            "seq_lens": seq_lens,
            "req_pool_indices": torch.arange(2, device=device),
        }
        return graphs.run(
            key=0,
            inputs=inputs,
            make_slot=lambda staged: SimpleNamespace(
                num_requests=2,
                tokens_per_request=TOKENS,
                commit_ct=torch.zeros(1, dtype=torch.int64, device=device),
            ),
            sim_max_len=7,
        )

    with (
        patch.object(eagle_post_verify_graphs, "_STAGED_SEQ_LENS", True),
        patch.object(spec_utils, "SIMULATE_ACC_LEN", -1.0),
    ):
        lengths = torch.tensor([100, 200], device=device)
        # eager warm-ups, then each slot's capture: every round takes the last one's lengths
        for _ in range(2 * eagle_post_verify_graphs._NUM_WARMUP + 2):
            lengths = run(lengths)[3]
        # the second slot's capture's lengths, through the first slot's replay
        want_capture = lengths.clone()
        round_n = run(lengths)[3]
        test.assertTrue(
            torch.equal(lengths, want_capture), "round N-1's lengths changed in N"
        )
        want_n = round_n.clone()
        round_n1 = run(round_n)[3]
        test.assertTrue(
            torch.equal(round_n, want_n), "round N's lengths changed in N+1"
        )
        test.assertNotEqual(round_n1.data_ptr(), round_n.data_ptr())
        round_n2 = run(round_n1)[3]
        test.assertEqual(round_n2.data_ptr(), round_n.data_ptr())
        test.assertTrue(torch.equal(round_n2, want_n + 6))
        with test.assertRaisesRegex(RuntimeError, "holds this batch's lengths"):
            run(round_n1)  # round N+1's slot is next: a batch still on its lengths


HIDDEN = 64
POOL_LEN = 1024


def _draft_extend_runner(max_bs):
    """A draft extend graph runner's static inputs (rows past a round stay at their fill) for
    batch sizes BATCH_SIZES, M-RoPE rows wider than any round's."""
    rows = max_bs * TOKENS

    def full(n, value, dtype=torch.int64):
        return torch.full((n,), value, dtype=dtype, device="cuda")

    buffers = SimpleNamespace(
        input_ids=full(rows, -7),
        seq_lens=full(max_bs, -7),
        positions=full(rows, -7),
        mrope_positions=torch.full((3, rows + 5), -7, device="cuda"),
        out_cache_loc=full(rows, -7),
        req_pool_indices=full(max_bs, -7),
        extend_seq_lens=full(max_bs, -7, torch.int32),
        num_correct_drafts=full(max_bs, -7, torch.int32),
        num_accept_tokens=full(max_bs, -7, torch.int32),
        select_index=full(max_bs, -7),
        mamba_track_indices=None,
        hidden_states=torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device="cuda"),
    )
    return SimpleNamespace(
        buffers=buffers, capture_bs=BATCH_SIZES, captured_req_width=TOKENS
    )


def _window(batch, req_to_token):
    """The round's write window, as prepare_draft_window stages it from the lengths."""
    cols = torch.arange(TOKENS, device="cuda")
    rows = req_to_token[batch.req_pool_indices.long()]
    return rows.gather(1, batch.seq_lens.long()[:, None] + cols).flatten().long()


def _check_extend_inputs(
    test, views, *, batch, accept_lens, predict, req_to_token, published, hidden
):
    """The draft extend inputs a graph wrote, against the eager path's (prepare_draft_extend_*)."""
    from sglang.kernels.ops.speculative.eagle import (
        prepare_draft_extend_inputs,
        prepare_draft_extend_layout,
    )

    correct, select, ids = prepare_draft_extend_inputs(accept_lens, predict, TOKENS)
    _, extend, post, (positions, _, mrope) = prepare_draft_extend_layout(
        batch.seq_lens, TOKENS, views.mrope_positions is not None
    )
    want = dict(
        input_ids=ids,
        seq_lens=post,
        positions=positions,
        out_cache_loc=_window(batch, req_to_token),
        req_pool_indices=batch.req_pool_indices,
        extend_seq_lens=extend,
        num_correct_drafts=correct,
        num_accept_tokens=accept_lens,
        select_index=select,
        hidden_states=hidden,
    )
    if views.mrope_positions is not None:
        want["mrope_positions"] = mrope
    for name, value in want.items():
        got = getattr(views, name)
        test.assertTrue(torch.equal(got, value.to(got.dtype)), name)
    new_seq_lens = batch.seq_lens + accept_lens
    test.assertTrue(
        torch.equal(published[batch.req_pool_indices.long()], new_seq_lens), "published"
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestPostVerifyGraphsMatchEager(CustomTestCase):
    def setUp(self):
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def _check(self, *, sim_acc_len, fused=False):
        # the worker's forced lengths, drawn by its graphs and its eager rounds alike;
        # the all-eager reference draws the same stream from its own generator
        worker_rng = simulated_acc_len_generator(0)
        reference_rng = simulated_acc_len_generator(0)
        graphs = EaglePostVerifyGraphs(
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(watermark_state=None)
            ),
            simulated_acc_len_rng=worker_rng,
        )
        generator = torch.Generator(device="cuda").manual_seed(0)
        stream = torch.cuda.Stream()
        with (
            torch.cuda.stream(stream),
            patch.object(spec_utils, "SIMULATE_ACC_LEN", sim_acc_len),
            patch.object(spec_utils, "SIMULATE_ACC_METHOD", "match-expected"),
            patch.object(spec_utils, "SIMULATE_ACC_TOKEN_MODE", "real-draft-token"),
            patch.object(spec_utils, "commit_mamba_states_after_verify"),
            patch(
                "sglang.srt.distributed.parallel_state.graph_capture", _graph_capture
            ),
            patch.object(eagle_utils, "_FUSED_ACCEPT", fused),
        ):
            for bs in BATCH_SIZES:
                # the verify graph's logits buffer: one per batch size, refilled
                logits_buf = torch.empty(bs * TOKENS, VOCAB, device="cuda")
                previous = None
                # every third round runs eagerly, as when its verify ran without a graph
                for i in range(ROUNDS * 3 // 2):
                    batch, verify_input, logits = _round(bs, generator)
                    logits_buf.copy_(logits)
                    with patch.object(eagle_utils, "_FUSED_ACCEPT", False):
                        want = _eager(batch, verify_input, logits, reference_rng)
                    graphed = i % 3 != 2
                    got = graphs.run(
                        batch=batch,
                        verify_input=verify_input,
                        logits_output=SimpleNamespace(
                            next_token_logits=logits_buf, next_token_topk_ids=None
                        ),
                        can_run_cuda_graph=graphed,
                    )
                    graphs.join()
                    if graphed:
                        self.assertIsNotNone(got)
                    else:
                        self.assertIsNone(got)
                        got = _eager(batch, verify_input, logits, worker_rng)
                    rows = want[2].clamp(min=0).long()
                    with self.subTest(bs=bs, round=i):
                        self.assertTrue(torch.equal(got[0][rows], want[0][rows]))
                        for name, g, w in zip(
                            ("accept_lens", "accept_index", "new_seq_lens", "bonus"),
                            got[1:5],
                            want[1:5],
                        ):
                            self.assertTrue(torch.equal(g, w), name)
                        # the host may still read a round's outputs in the next round
                        if previous is not None:
                            for kept, snapshot in zip(*previous):
                                self.assertTrue(torch.equal(kept, snapshot))
                    previous = (got[:5], [t.clone() for t in got[:5]])

    def test_greedy(self):
        self._check(sim_acc_len=-1.0)

    def test_forced_acceptance(self):
        self._check(sim_acc_len=4.8)

    def test_forced_acceptance_with_one_launch_load(self):
        # SGLANG_Q35MF_MKH_N3C: inputs and the pinned forced length in one launch
        with patch.object(eagle_post_verify_graphs, "_ONE_LAUNCH_LOAD", True):
            self._check(sim_acc_len=4.8)

    def test_fused_accept_greedy(self):
        self._check(sim_acc_len=-1.0, fused=True)

    def test_fused_accept_forced_acceptance(self):
        self._check(sim_acc_len=4.8, fused=True)

    def test_lengths_taken_from_a_slot_outlive_the_next_round(self):
        """As the CPU test, with captured CUDA graphs replaying into the slots' outputs."""
        graphs = _staged_length_graphs("cuda")
        stream = torch.cuda.Stream()
        with (
            torch.cuda.stream(stream),
            patch(
                "sglang.srt.distributed.parallel_state.graph_capture", _graph_capture
            ),
        ):
            _check_staged_lengths(self, graphs, device="cuda")

    def test_the_bonus_in_int64_is_the_int32_bonus_cast(self):
        """SGLANG_PERFLL_STEP5A_BONUS_I64: the commit-outputs launch writes the bonus as int64,
        every value the int32 launch writes, so the relay's cast becomes the identity."""
        generator = torch.Generator(device="cuda").manual_seed(2)
        for bs in BATCH_SIZES:
            batch, verify_input, logits = _round(bs, generator)
            predict, accept_lens, accept_index, _, _ = _eager(
                batch, verify_input, logits, simulated_acc_len_generator(0)
            )
            outputs = {
                dtype: prepare_verify_commit_outputs(
                    predict,
                    accept_index,
                    accept_lens,
                    batch.seq_lens,
                    num_draft_tokens=TOKENS,
                    bonus_dtype=dtype,
                )
                for dtype in (torch.int32, torch.int64)
            }
            with self.subTest(bs=bs):
                narrow, wide = outputs[torch.int32][1], outputs[torch.int64][1]
                self.assertEqual(wide.dtype, torch.int64)
                self.assertTrue(torch.equal(wide, narrow.to(torch.int64)))
                self.assertIs(wide.to(torch.int64), wide)
                for a, b in zip(outputs[torch.int32][0:1], outputs[torch.int64][0:1]):
                    self.assertTrue(torch.equal(a, b))

    def test_commit_outputs_write_the_draft_extend_runner_inputs(self):
        """SGLANG_PERFLL_RS_D1: the commit-outputs launch writes the draft extend runner's
        inputs in place, every value the eager path copies, and publishes the new lengths."""
        generator = torch.Generator(device="cuda").manual_seed(3)
        req_to_token = torch.arange(
            64 * POOL_LEN, dtype=torch.int32, device="cuda"
        ).view(64, POOL_LEN)
        runner = _draft_extend_runner(max(BATCH_SIZES))
        for bs in BATCH_SIZES:
            for mrope in (False, True):
                batch, verify_input, logits = _round(bs, generator)
                predict, accept_lens, accept_index, _, _ = _eager(
                    batch, verify_input, logits, simulated_acc_len_generator(0)
                )
                published = torch.full((64,), -1, dtype=torch.int64, device="cuda")
                views = make_draft_extend_inputs(
                    runner_buffers=runner.buffers,
                    num_requests=bs,
                    width=TOKENS,
                    mrope=mrope,
                    published_seq_lens=published,
                )
                hidden = torch.randn(bs * TOKENS, HIDDEN, device="cuda").to(
                    torch.bfloat16
                )
                views.hidden_states.copy_(hidden)
                new_seq_lens, _, _, draft = prepare_verify_commit_outputs(
                    predict,
                    accept_index,
                    accept_lens,
                    batch.seq_lens,
                    num_draft_tokens=TOKENS,
                    extend_layout=True,
                    extend_mrope=mrope,
                    runner_inputs=views,
                    req_pool_indices=batch.req_pool_indices,
                    runner_write_window=_window(batch, req_to_token),
                )
                with self.subTest(bs=bs, mrope=mrope):
                    _check_extend_inputs(
                        self,
                        views,
                        batch=batch,
                        accept_lens=accept_lens,
                        predict=predict,
                        req_to_token=req_to_token,
                        published=published,
                        hidden=hidden,
                    )
                    # the draft-extend outputs are the runner's views
                    self.assertIs(draft[2], views.input_ids)
                    self.assertIs(draft[3][2], views.seq_lens)
                    others = torch.ones(64, dtype=torch.bool, device="cuda")
                    others[batch.req_pool_indices.long()] = False
                    self.assertTrue(bool((published[others] == -1).all()))
                    self.assertTrue(
                        torch.equal(new_seq_lens, batch.seq_lens + accept_lens)
                    )

    def test_graphs_write_the_draft_extend_inputs_every_round(self):
        """SGLANG_PERFLL_RS_D1 through the post-verify graphs: warm-ups, both slots' captures
        and replays write the runner's inputs and the hidden rows the verify left, and hand the
        views to the draft extend after the layout."""
        generator = torch.Generator(device="cuda").manual_seed(4)
        req_to_token = torch.arange(
            64 * POOL_LEN, dtype=torch.int32, device="cuda"
        ).view(64, POOL_LEN)
        runner = _draft_extend_runner(max(BATCH_SIZES))
        published = torch.full((64,), -1, dtype=torch.int64, device="cuda")
        target = SimpleNamespace(
            model_runner=SimpleNamespace(
                watermark_state=None, model_config=SimpleNamespace(model_is_mrope=True)
            )
        )
        with envs.SGLANG_PST_SPEC_EXTEND_LAYOUT.override(True):
            graphs = EaglePostVerifyGraphs(
                target_worker=target,
                simulated_acc_len_rng=simulated_acc_len_generator(0),
            )
        graphs.enable_rs_d1(
            runner=runner, req_to_token=req_to_token, published_seq_lens=published
        )
        stream = torch.cuda.Stream()
        with (
            torch.cuda.stream(stream),
            patch.object(spec_utils, "SIMULATE_ACC_LEN", -1.0),
            patch.object(spec_utils, "commit_mamba_states_after_verify"),
            patch(
                "sglang.srt.distributed.parallel_state.graph_capture", _graph_capture
            ),
        ):
            for bs in BATCH_SIZES:
                logits_buf = torch.empty(bs * TOKENS, VOCAB, device="cuda")
                hidden_buf = torch.empty(
                    bs * TOKENS, HIDDEN, dtype=torch.bfloat16, device="cuda"
                )
                for i in range(ROUNDS):
                    batch, verify_input, logits = _round(bs, generator)
                    # the round's write window, as the verify's KV location plan prepares it
                    verify_input.prepared_out_cache_loc = _window(batch, req_to_token)
                    logits_buf.copy_(logits)
                    hidden_buf.copy_(torch.randn(bs * TOKENS, HIDDEN, device="cuda"))
                    got = graphs.run(
                        batch=batch,
                        verify_input=verify_input,
                        logits_output=SimpleNamespace(
                            next_token_logits=logits_buf,
                            next_token_topk_ids=None,
                            hidden_states=hidden_buf,
                        ),
                        can_run_cuda_graph=True,
                    )
                    graphs.join()
                    torch.cuda.synchronize()
                    with self.subTest(bs=bs, round=i):
                        views = got[5][4]
                        self.assertIsInstance(views, DraftExtendInputs)
                        self.assertIs(got[5][2], views.input_ids)
                        _check_extend_inputs(
                            self,
                            views,
                            batch=batch,
                            accept_lens=got[1],
                            predict=got[0],
                            req_to_token=req_to_token,
                            published=published,
                            hidden=hidden_buf,
                        )


def _sampled(batch, *, generator):
    """The round's batch with T0.6 / top-k / top-p sampling on every request."""
    bs = len(batch.seq_lens)
    info = SimpleNamespace(**vars(batch.sampling_info))
    info.is_all_greedy = False
    info.need_top_k_sampling = True
    info.need_top_p_sampling = True
    info.temperatures = torch.full((bs, 1), 0.6, device="cuda")
    info.top_ks = torch.randint(2, TOP_K + 1, (bs,), device="cuda", generator=generator)
    info.top_ps = torch.full((bs,), 0.95, device="cuda")
    return SimpleNamespace(**{**vars(batch), "sampling_info": info})


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestFusedAcceptMatchesUnfused(CustomTestCase):
    """SGLANG_Q35MF_FUSED_ACCEPT: every output of eagle_sample and of the commit
    outputs built on it (predict at every node, accept lengths and index, sequence
    lengths, bonus, draft-extend inputs, commit steps) equals the unfused tail's."""

    def setUp(self):
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def _run(self, batch, verify_input, logits, *, fused, max_top_k, sim_len, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with patch.object(eagle_utils, "_FUSED_ACCEPT", fused):
            predict, accept_lens, accept_index = eagle_sample(
                verify_input,
                batch,
                SimpleNamespace(next_token_logits=logits.clone()),
                uno_target_max_top_k=max_top_k,
                simulated_acc_len=sim_len,
                sparse_bonus_argmax=max_top_k is not None,
            )
        commit = prepare_verify_commit_outputs(
            predict,
            accept_index,
            accept_lens,
            batch.seq_lens,
            num_draft_tokens=TOKENS,
            mamba_track_interval=64,
        )
        new_seq_lens, bonus, (last_steps, track_steps), extend_inputs = commit
        return dict(
            predict=predict,
            accept_lens=accept_lens,
            accept_index=accept_index,
            new_seq_lens=new_seq_lens,
            bonus=bonus,
            last_steps=last_steps,
            track_steps=track_steps,
            correct=extend_inputs[0],
            select=extend_inputs[1],
            ids=extend_inputs[2],
        )

    def _compare(self, *, sim_acc_len, token_mode, packed):
        generator = torch.Generator(device="cuda").manual_seed(1)
        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(world_size=1),
            attn_tp_group=SimpleNamespace(world_size=1),
        )
        with (
            patch.object(spec_utils, "SIMULATE_ACC_LEN", sim_acc_len),
            patch.object(spec_utils, "SIMULATE_ACC_TOKEN_MODE", token_mode),
            patch.object(eagle_utils, "_PACKED_VERIFY_BCAST", packed),
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
        ):
            for bs in FUSED_BATCH_SIZES:
                for sampling in ("greedy", "compact", "dense"):
                    for length in (1, 3, TOKENS) if sim_acc_len > 0 else (None,):
                        batch, verify_input, logits = _round(
                            bs, generator, vocab=SAMPLED_VOCAB
                        )
                        if sampling != "greedy":
                            batch = _sampled(batch, generator=generator)
                        max_top_k = TOP_K if sampling == "compact" else None
                        sim_len = (
                            None
                            if length is None
                            else torch.tensor([length], device="cuda")
                        )
                        kw = dict(max_top_k=max_top_k, sim_len=sim_len, seed=bs)
                        want = self._run(batch, verify_input, logits, fused=False, **kw)
                        got = self._run(batch, verify_input, logits, fused=True, **kw)
                        with self.subTest(bs=bs, sampling=sampling, length=length):
                            for name, w in want.items():
                                g = got[name]
                                if w is None:
                                    self.assertIsNone(g, name)
                                    continue
                                self.assertEqual(g.dtype, w.dtype, name)
                                self.assertTrue(torch.equal(g, w), name)

    def test_greedy_check_and_sampled_targets(self):
        for packed in (False, True):
            with self.subTest(packed=packed):
                self._compare(sim_acc_len=-1.0, token_mode="fixed", packed=packed)

    def test_forced_acceptance_of_real_draft_tokens(self):
        for packed in (False, True):
            with self.subTest(packed=packed):
                self._compare(
                    sim_acc_len=4.8, token_mode="real-draft-token", packed=packed
                )

    def test_forced_acceptance_of_fixed_tokens(self):
        self._compare(sim_acc_len=4.8, token_mode="fixed", packed=True)


# ---- SGLANG_Q38_SPEC_STEP_GRAPH: the decode call as one graph ----


class _HostGraph:
    """torch.cuda.CUDAGraph on a CPU host: capture runs the body eagerly, replay counts."""

    replays: list = []

    def __init__(self, keep_graph=False):
        self.keep_graph = keep_graph

    def instantiate(self):
        pass

    def replay(self):
        _HostGraph.replays.append(self)


class _StepPV:
    """The post-verify graphs' side of the step-graph protocol, on the host: the slot index
    alternates over the rounds, whichever way they run."""

    def __init__(self):
        self.last_turn, self.forced, self.step = None, [], None
        self.after = []
        self.sim_rng = SimpleNamespace(get_state=lambda: None, set_state=lambda s: None)

    def next_turn(self):
        return 0 if self.last_turn is None else self.last_turn ^ 1

    @contextmanager
    def forced_turn(self, turn):
        self.forced.append(turn)
        self.turn = turn
        yield

    @contextmanager
    def step_capture(self, step):
        self.step, self.turn = step, step.turn
        try:
            yield
        finally:
            self.step = None

    def round(self):
        # what EaglePostVerifyGraphs.run leaves on the host
        self.last_turn = self.turn
        slot = SimpleNamespace(next_draft=("staging", self.turn))
        if self.step is not None:
            self.step.used.append(SimpleNamespace(state=None, slot=slot, turn=self.turn))
        return slot

    def join(self):
        pass

    def draw_sim_value(self, max_len):
        return 2

    def host_state(self):
        return self.last_turn

    def restore_host_state(self, saved):
        self.last_turn = saved

    def after_step_replay(self, used):
        self.after.append(used.turn)
        self.last_turn = used.turn


class _HostStepWorker:
    """A decode call's host side: counts its rounds, publishes, notes step2."""

    topk = 1
    speculative_num_steps = TOKENS - 1
    speculative_num_draft_tokens = TOKENS
    _rs_d1_published = None

    def __init__(self, pv, fail=None):
        self.pv, self.fail, self.calls = pv, fail, []
        self._step2 = SimpleNamespace(
            check=None,
            counted=0,
            notes=[],
            count_draft=self._count,
            note_extend=lambda batch, next_draft, new_seq_lens: self._step2.notes.append(
                next_draft
            ),
        )
        runner = lambda: SimpleNamespace(_staged_inputs="stale", _prefilled_inputs="stale")
        self.target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(decode_cuda_graph_runner=runner())
        )
        self.draft_worker = SimpleNamespace(
            cuda_graph_runner=runner(),
            cuda_graph_runner_for_draft_extend=runner(),
            step2_staged=None,
        )

    def _count(self, batch):
        self._step2.counted += 1
        return getattr(self, "staging", None)

    def _forward_decode(self, batch, on_publish, gb, pp, *, step2_staged):
        if self.fail is not None:
            raise self.fail
        slot = self.pv.round()
        self._step2.note_extend(batch, slot.next_draft, None)
        self.calls.append(step2_staged)
        new_seq_lens = batch.seq_lens + 1
        if on_publish is not None:
            on_publish(new_seq_lens)
        return GenerationBatchResult(
            new_seq_lens=new_seq_lens,
            next_draft_input=SimpleNamespace(bonus_tokens=new_seq_lens),
            extra_keep_alive_refs=[],
        )


def _host_step_batch():
    return SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        seq_lens=torch.tensor([5, 9]),
        spec_info=SimpleNamespace(num_tokens_per_req=TOKENS),
        sampling_info=SimpleNamespace(vocab_size=VOCAB, is_all_greedy=True),
    )


@contextmanager
def _host_step_graphs(*, eligible=True):
    """spec_step_graph on a CPU host: the capture runs the body once, a replay only counts."""
    from sglang.srt.speculative import spec_step_graph

    _HostGraph.replays = []
    with (
        patch.object(spec_utils, "SIMULATE_ACC_LEN", -1.0),
        patch.object(torch.cuda, "CUDAGraph", _HostGraph),
        patch.object(torch.cuda, "graph", lambda *a, **kw: nullcontext()),
        patch.object(torch.cuda, "graph_pool_handle", lambda: object()),
        patch.object(torch.cuda, "current_stream", lambda: None),
        patch("sglang.srt.distributed.parallel_state.graph_capture", _graph_capture),
        patch.object(spec_step_graph, "embedding_replays", nullcontext),
        patch.object(spec_step_graph, "host_reads", lambda graph, allowed: []),
        patch.object(
            spec_step_graph.SpecStepGraphs,
            "_ineligible",
            staticmethod(lambda worker, batch: None if eligible else "sampling"),
        ),
        patch.object(
            spec_step_graph.SpecStepGraphs,
            "_key",
            lambda self, worker, batch, staged: (len(batch.seq_lens),),
        ),
    ):
        pv = _StepPV()
        yield spec_step_graph, pv, spec_step_graph.SpecStepGraphs(
            post_verify_graphs=pv, sim_max_len=TOKENS
        )


class TestSpecStepGraphs(CustomTestCase):
    """SGLANG_Q38_SPEC_STEP_GRAPH on a CPU host: which rounds run today's path, and the host
    state a replayed round leaves exactly as today's round would."""

    def _run(self, graphs, worker, batch, published=None):
        on_publish = None if published is None else published.append
        out = graphs.run(worker, batch, on_publish, None, None)
        return out

    def test_off_by_default(self):
        from sglang.srt.speculative import spec_step_graph

        self.assertFalse(envs.SGLANG_Q38_SPEC_STEP_GRAPH.get())
        self.assertFalse(spec_step_graph.ENABLED)
        worker = eagle_worker_v2.EAGLEWorkerV2.__new__(eagle_worker_v2.EAGLEWorkerV2)
        self.assertIsNone(worker._step_graphs)

    def test_warmup_capture_then_one_launch_per_round(self):
        with _host_step_graphs() as (ssg, pv, graphs):
            worker, batch = _HostStepWorker(pv), _host_step_batch()
            published = []
            for i in range(ssg.WARMUP_RUNS):
                self.assertIsNotNone(self._run(graphs, worker, batch, published))
            # every warm-up round ran today's path, on the slot of the round's parity
            self.assertEqual(len(worker.calls), ssg.WARMUP_RUNS)
            self.assertEqual(pv.forced, [i % 2 for i in range(ssg.WARMUP_RUNS)])
            self.assertEqual(worker._step2.counted, ssg.WARMUP_RUNS)
            self.assertEqual(_HostGraph.replays, [])
            # one capture per parity: the body runs once in python, the graph runs the round
            for parity in (0, 1):
                out = self._run(graphs, worker, batch, published)
                self.assertEqual(len(worker.calls), ssg.WARMUP_RUNS + 1 + parity)
                self.assertEqual(len(_HostGraph.replays), 1 + parity)
            # replays: no python body, the host state today's round leaves
            for i in range(6):
                before = len(published)
                out = self._run(graphs, worker, batch, published)
                self.assertEqual(len(worker.calls), ssg.WARMUP_RUNS + 2)
                self.assertEqual(len(_HostGraph.replays), 3 + i)
                self.assertEqual(pv.after[-1], i % 2)
                self.assertEqual(worker._step2.notes[-1], ("staging", i % 2))
                self.assertEqual(len(published), before + 1)
                self.assertIs(published[-1], out.new_seq_lens)
            self.assertEqual(worker._step2.counted, ssg.WARMUP_RUNS + 8)
            # a replayed round's result is a copy the scheduler may annotate
            out.extra_keep_alive_refs.append("scheduler")
            again = self._run(graphs, worker, batch)
            self.assertEqual(self._run(graphs, worker, batch).extra_keep_alive_refs, [])
            self.assertIsNot(again.next_draft_input, out.next_draft_input)
            # runner records of their last load describe rounds the graph ran: forgotten
            self.assertIsNone(worker.draft_worker.cuda_graph_runner._staged_inputs)
            self.assertEqual(graphs.replays, 2 + 6 + 2)

    def test_an_ineligible_batch_is_not_counted(self):
        # today's path then counts its own step2 staging, as before
        with _host_step_graphs(eligible=False) as (ssg, pv, graphs):
            worker = _HostStepWorker(pv)
            self.assertIsNone(self._run(graphs, worker, _host_step_batch()))
            self.assertEqual(worker._step2.counted, 0)
            self.assertEqual(worker.calls, [])
            self.assertEqual(graphs.fallbacks, {"sampling": 1})

    def test_other_host_fields_or_staging_run_todays_path(self):
        with _host_step_graphs() as (ssg, pv, graphs):
            worker, batch = _HostStepWorker(pv), _host_step_batch()
            for _ in range(ssg.WARMUP_RUNS + 2):
                self._run(graphs, worker, batch)
            calls = len(worker.calls)
            # a host field the capture saw differs: today's path, staged inputs as counted
            batch.sampling_info.vocab_size = VOCAB + 1
            self._run(graphs, worker, batch)
            self.assertEqual(len(worker.calls), calls + 1)
            self.assertEqual(graphs.fallbacks["inputs"], 1)
            batch.sampling_info.vocab_size = VOCAB
            # staged draft inputs from another post-verify slot than the capture's: today's
            # path, handed the staging step2 counted
            worker.staging = ("staging", 9)
            self._run(graphs, worker, batch)
            self.assertEqual(worker.calls[-1], ("staging", 9))
            self.assertEqual(graphs.fallbacks["staged_draft"], 1)
            worker.staging = None
            self._run(graphs, worker, batch)
            self.assertEqual(len(worker.calls), calls + 2)

    def test_a_refused_capture_runs_todays_path_for_the_key(self):
        with _host_step_graphs() as (ssg, pv, graphs):
            worker, batch = _HostStepWorker(pv), _host_step_batch()
            for _ in range(ssg.WARMUP_RUNS):
                self._run(graphs, worker, batch)
            last_turn = pv.last_turn
            worker.fail = RuntimeError("operation not permitted when stream is capturing")
            with self.assertRaisesRegex(RuntimeError, "not permitted"):
                # the capture is refused, then today's path runs the round (and fails here too)
                self._run(graphs, worker, batch)
            self.assertEqual(pv.last_turn, last_turn)
            self.assertIsNone(worker.draft_worker.step2_staged)
            worker.fail = None
            for _ in range(4):
                self._run(graphs, worker, batch)
            self.assertEqual(_HostGraph.replays, [])
            self.assertEqual(graphs.fallbacks["refused"], 4)

    def test_post_verify_slots_follow_the_round_parity(self):
        """The post-verify graphs under step graphs: an eager round takes the slot of the
        round's parity, a captured round notes its slot and never warms up or captures one,
        and a replayed round leaves the host state of today's round."""
        outer = EaglePostVerifyGraphs(
            target_worker=_target_worker(), simulated_acc_len_rng=None
        )
        outer._graphs = graphs = _staged_length_graphs("cpu")

        def run():
            return graphs.run(
                key=0,
                inputs={
                    "seq_lens": torch.tensor([100, 200]),
                    "req_pool_indices": torch.arange(2),
                },
                make_slot=lambda staged: SimpleNamespace(
                    num_requests=2,
                    tokens_per_request=TOKENS,
                    commit_ct=torch.zeros(1, dtype=torch.int64),
                    next_draft=object(),
                ),
                sim_max_len=7,
            )

        with (
            patch.object(spec_utils, "SIMULATE_ACC_LEN", -1.0),
            patch.object(torch.cuda, "stream", lambda stream: nullcontext()),
        ):
            with self.assertRaisesRegex(RuntimeError, "not captured yet"):
                with outer.step_capture(SimpleNamespace(turn=0, sim=None, used=[])):
                    run()
            for _ in range(2 * eagle_post_verify_graphs._NUM_WARMUP + 2):
                run()
            turns = []
            for turn in (1, 1, 0):
                with outer.forced_turn(turn):
                    run()
                turns.append(graphs.last_turn)
            self.assertEqual(turns, [1, 1, 0])
            self.assertEqual(outer.next_turn(), 1)
            step = SimpleNamespace(turn=1, sim=None, used=[])
            with outer.step_capture(step):
                run()
            self.assertEqual([u.turn for u in step.used], [1])
            self.assertIs(step.used[0].slot, graphs.last_slot)
            outer.after_step_replay(step.used[0])
            self.assertEqual(outer.next_turn(), 0)
            self.assertIs(outer.next_draft, step.used[0].slot.next_draft)
            saved = outer.host_state()
            run()
            outer.restore_host_state(saved)
            self.assertEqual(outer.next_turn(), 0)

    def test_a_round_without_its_post_verify_graph_is_refused(self):
        with _host_step_graphs() as (ssg, pv, graphs):
            worker, batch = _HostStepWorker(pv), _host_step_batch()
            for _ in range(ssg.WARMUP_RUNS):
                self._run(graphs, worker, batch)
            pv.round = lambda: SimpleNamespace(next_draft=None)  # an eager verify
            self._run(graphs, worker, batch)
            self.assertEqual(_HostGraph.replays, [])
            self.assertEqual(len(worker.calls), ssg.WARMUP_RUNS + 2)


class _ToyStepWorker:
    """A decode call of today's shape on one GPU: a draft graph, glue, a verify graph,
    SGLang's post-verify graphs (real), then an eager draft extend. The models are lookup
    tables: the target's next token after token t at position p is argmax(table[(t + p) % V]),
    the draft agrees with it on a random part of the vocabulary, so accept lengths vary."""

    topk = 1
    speculative_num_steps = TOKENS - 1
    speculative_num_draft_tokens = TOKENS
    _rs_d1_published = None
    _step2 = None

    def __init__(self, models, pv, max_bs):
        self.table, self.draft_next, self.embed = models
        self.pv = pv
        self.target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(decode_cuda_graph_runner=None)
        )
        self.draft_worker = SimpleNamespace(
            cuda_graph_runner=None,
            cuda_graph_runner_for_draft_extend=None,
            step2_staged=None,
        )
        dev, vocab = "cuda", self.table.shape[0]
        rows = max_bs * TOKENS
        self.d_bonus = torch.zeros(max_bs, dtype=torch.int64, device=dev)
        self.d_seq = torch.zeros(max_bs, dtype=torch.int64, device=dev)
        self.d_tokens = torch.zeros(max_bs, TOKENS, dtype=torch.int64, device=dev)
        self.v_tokens = torch.zeros(rows, dtype=torch.int64, device=dev)
        self.v_pos = torch.zeros(rows, dtype=torch.int64, device=dev)
        self.logits = torch.zeros(rows, vocab, device=dev)
        cols = torch.arange(TOKENS, device=dev)
        next_token = torch.where(cols < TOKENS - 1, cols + 1, -1)
        self.tree = {
            bs: dict(
                retrieve_index=torch.arange(bs * TOKENS, device=dev).view(bs, TOKENS),
                retrieve_next_token=next_token.expand(bs, TOKENS).contiguous(),
                retrieve_next_sibling=torch.full((bs, TOKENS), -1, device=dev),
            )
            for bs in range(1, max_bs + 1)
        }
        self.draft, self.verify = {}, {}
        for bs in range(1, max_bs + 1):
            self.draft[bs] = self._capture(lambda bs=bs: self._draft_body(bs))
            self.verify[bs] = self._capture(lambda bs=bs: self._verify_body(bs))

    @staticmethod
    def _capture(body):
        body()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            body()
        return graph

    def _draft_body(self, bs):
        token = self.d_bonus[:bs]
        for j in range(TOKENS):
            self.d_tokens[:bs, j] = token
            token = self.draft_next[(token + self.d_seq[:bs] + j) % self.table.shape[0]]

    def _verify_body(self, bs):
        n = bs * TOKENS
        row = (self.v_tokens[:n] + self.v_pos[:n]) % self.table.shape[0]
        self.logits[:n].copy_(self.table[row])

    def _forward_decode(self, batch, on_publish, gb, pp, *, step2_staged=None):
        bs = len(batch.seq_lens)
        n = bs * TOKENS
        self.d_bonus[:bs].copy_(batch.spec_info.bonus_tokens)
        self.d_seq[:bs].copy_(batch.seq_lens)
        self.draft[bs].replay()
        positions = batch.seq_lens[:, None] + torch.arange(TOKENS, device="cuda")
        self.v_tokens[:n].copy_(self.d_tokens[:bs].flatten())
        self.v_pos[:n].copy_(positions.flatten())
        self.verify[bs].replay()
        verify_input = SimpleNamespace(
            topk=1,
            tree_topk=1,
            draft_probs=None,
            draft_token=self.v_tokens[:n],
            draft_token_num=TOKENS,
            max_tree_depth=TOKENS,
            prepared_out_cache_loc=None,
            **self.tree[bs],
        )
        # as today's draft: the batch now carries the verify input (the scheduler restores it)
        batch.spec_info = verify_input
        verify_batch = SimpleNamespace(
            device="cuda",
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=batch.seq_lens,
            req_pool_indices=batch.req_pool_indices,
            sampling_info=batch.sampling_info,
            has_grammar=False,
            hisparse_coordinator=None,
            mamba_track_indices=None,
            tree_cache=SimpleNamespace(page_size=64),
            return_logprob=False,
        )
        out = self.pv.run(
            batch=verify_batch,
            verify_input=verify_input,
            logits_output=SimpleNamespace(
                next_token_logits=self.logits[:n],
                next_token_topk_ids=None,
                next_token_logits_vocab_shard=None,
                hidden_states=None,
            ),
            can_run_cuda_graph=True,
        )
        predict, accept_lens, accept_index, new_seq_lens, bonus = out[:5]
        if on_publish is not None:
            on_publish(new_seq_lens)
        # the draft extend: the next round's draft input from the accepted tokens
        hidden = self.embed[bonus.long()] * accept_lens[:, None].float()
        self.pv.join()
        return GenerationBatchResult(
            next_token_ids=predict,
            accept_lens=accept_lens,
            accept_index=accept_index,
            new_seq_lens=new_seq_lens,
            next_draft_input=EagleDraftInput(bonus_tokens=bonus, hidden_states=hidden),
            can_run_cuda_graph=True,
        )


def _toy_models(vocab, generator):
    table = torch.randn(vocab, vocab, device="cuda", generator=generator)
    target_next = table.argmax(-1)
    agree = torch.rand(vocab, device="cuda", generator=generator) < 0.7
    draft_next = torch.where(agree, target_next, (target_next + 1) % vocab)
    embed = torch.randn(vocab, 16, device="cuda", generator=generator)
    return table, draft_next, embed


def _toy_batch(bs, vocab, generator, *, sampled):
    batch, _, _ = _round(bs, generator, vocab=vocab)
    if sampled:
        batch = _sampled(batch, generator=generator)
    info = SimpleNamespace(
        **vars(batch.sampling_info), has_custom_logit_processor=False, vocab_size=vocab
    )
    return SimpleNamespace(
        device="cuda",
        forward_mode=ForwardMode.DECODE,
        is_extend_in_batch=False,
        has_grammar=False,
        return_logprob=False,
        hisparse_coordinator=None,
        multimodal_inputs=None,
        mamba_track_indices=None,
        seq_lens=batch.seq_lens,
        req_pool_indices=batch.req_pool_indices,
        sampling_info=info,
        spec_info=EagleDraftInput(
            bonus_tokens=torch.randint(0, vocab, (bs,), device="cuda", generator=generator),
            hidden_states=torch.zeros(bs, 16, device="cuda"),
        ),
    )


def _next_round(batch, out, *, arrival=None):
    """What the scheduler hands the next round: fresh tensors of the round's outputs; with
    ``arrival`` (request, seq_len, bonus, pool index), a request joined by KV transfer replaces
    one (the composition changes, the batch size does not)."""
    seq_lens = out.new_seq_lens.clone()
    bonus = out.next_draft_input.bonus_tokens.long().clone()
    hidden = out.next_draft_input.hidden_states.clone()
    pool = batch.req_pool_indices.clone()
    if arrival is not None:
        r, length, token, index = arrival
        seq_lens[r], bonus[r], pool[r], hidden[r] = length, token, index, 0.0
    return SimpleNamespace(
        **{
            **vars(batch),
            "seq_lens": seq_lens,
            "req_pool_indices": pool,
            "spec_info": EagleDraftInput(bonus_tokens=bonus, hidden_states=hidden),
        }
    )


@unittest.skipUnless(
    torch.cuda.is_available()
    and importlib.util.find_spec("cuda") is not None
    and importlib.util.find_spec("cuda.bindings") is not None,
    "needs a GPU and cuda-python",
)
class TestSpecStepGraphsMatchEager(CustomTestCase):
    """The step graph embeds today's graphs and captures the glue between them: every round,
    captured or replayed, equals bitwise today's path run on the same inputs (a second worker
    with its own post-verify graphs and forced-length stream), greedy, with forced acceptance
    of real draft tokens and without, at batch sizes 1-4, with random accept lengths, and a
    request that joins by KV transfer mid-run; the previous round's outputs stay intact. A
    sampled batch (seeded per round) runs today's path in both workers, since an embedded
    sub-graph's torch RNG would redraw the same numbers."""

    ROUNDS = 24

    def setUp(self):
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def _world(self, models, vocab, rng_seed):
        pv = EaglePostVerifyGraphs(
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(watermark_state=None)
            ),
            simulated_acc_len_rng=simulated_acc_len_generator(rng_seed),
        )
        return _ToyStepWorker(models, pv, max_bs=4)

    def _check(self, *, sim_acc_len, sampled=False):
        from sglang.srt.speculative import spec_step_graph

        vocab = SAMPLED_VOCAB if sampled else VOCAB
        generator = torch.Generator(device="cuda").manual_seed(5)
        models = _toy_models(vocab, generator)
        commits = torch.zeros(1, device="cuda")
        stream = torch.cuda.Stream()
        with (
            torch.cuda.stream(stream),
            patch.object(spec_step_graph, "ENABLED", True),
            patch.object(spec_utils, "SIMULATE_ACC_LEN", sim_acc_len),
            patch.object(spec_utils, "SIMULATE_ACC_METHOD", "match-expected"),
            patch.object(spec_utils, "SIMULATE_ACC_TOKEN_MODE", "real-draft-token"),
            # the side-stream commit graph needs work of its own to capture
            patch.object(
                spec_utils,
                "commit_mamba_states_after_verify",
                lambda *a, **kw: commits.add_(1),
            ),
            patch(
                "sglang.srt.distributed.parallel_state.graph_capture", _graph_capture
            ),
            # one rank: today's sampled verify broadcasts its result over the TP group
            get_parallel().override(tp_group=SimpleNamespace(world_size=1)),
        ):
            for bs in (1, 2, 3, 4):
                graphed, today = self._world(models, vocab, 0), self._world(models, vocab, 0)
                step_graphs = spec_step_graph.SpecStepGraphs(
                    post_verify_graphs=graphed.pv, sim_max_len=TOKENS
                )
                batch_g = _toy_batch(bs, vocab, generator, sampled=sampled)
                batch_t = SimpleNamespace(**vars(batch_g))
                previous = None
                for i in range(self.ROUNDS):
                    draft_g, draft_t = batch_g.spec_info, batch_t.spec_info
                    bonus_g = draft_g.bonus_tokens
                    torch.cuda.manual_seed(1000 + i)
                    got = step_graphs.run(graphed, batch_g, None, None, None)
                    if got is None:
                        got = graphed._forward_decode(batch_g, None, None, None)
                    torch.cuda.manual_seed(1000 + i)
                    want = today._forward_decode(batch_t, None, None, None)
                    # the scheduler's forward isolation puts the draft input back
                    batch_g.spec_info, batch_t.spec_info = draft_g, draft_t
                    # a capture rebinds the draft input's fields only while it records
                    self.assertIs(draft_g.bonus_tokens, bonus_g)
                    rows = want.accept_index.clamp(min=0).long()
                    with self.subTest(bs=bs, round=i):
                        self.assertTrue(
                            torch.equal(got.next_token_ids[rows], want.next_token_ids[rows])
                        )
                        for name in ("accept_lens", "accept_index", "new_seq_lens"):
                            self.assertTrue(
                                torch.equal(getattr(got, name), getattr(want, name)), name
                            )
                        for name in ("bonus_tokens", "hidden_states"):
                            self.assertTrue(
                                torch.equal(
                                    getattr(got.next_draft_input, name),
                                    getattr(want.next_draft_input, name),
                                ),
                                name,
                            )
                        # the host may still read a round's outputs in the next round
                        if previous is not None:
                            for name, kept, snapshot in previous:
                                self.assertTrue(torch.equal(kept, snapshot), name)
                    previous = [
                        (name, t, t.clone())
                        for name, t in (
                            ("accept_lens", got.accept_lens),
                            ("new_seq_lens", got.new_seq_lens),
                            ("next_token_ids", got.next_token_ids),
                            ("bonus_tokens", got.next_draft_input.bonus_tokens),
                        )
                    ]
                    arrival = None
                    if i == self.ROUNDS - 6:
                        arrival = (bs - 1, 300 + i, 7, 40 + i)
                    batch_g = _next_round(batch_g, got, arrival=arrival)
                    batch_t = _next_round(batch_t, want, arrival=arrival)
                with self.subTest(bs=bs, check="engagement"):
                    if sampled:
                        self.assertEqual(step_graphs.replays, 0)
                        self.assertEqual(
                            step_graphs.fallbacks["rng_sampling"], self.ROUNDS
                        )
                    else:
                        warm = spec_step_graph.WARMUP_RUNS
                        self.assertEqual(step_graphs.replays, self.ROUNDS - warm)
                        self.assertEqual(step_graphs.fallbacks["warmup"], warm)

    def test_greedy(self):
        self._check(sim_acc_len=-1.0)

    def test_forced_acceptance_of_real_draft_tokens(self):
        self._check(sim_acc_len=4.8)

    def test_sampled_runs_todays_path(self):
        self._check(sim_acc_len=-1.0, sampled=True)

    def test_child_graphs_and_glue_replay_in_order(self):
        from sglang.srt.speculative import spec_step_graph

        x = torch.ones(8, device="cuda")
        y = torch.zeros(8, device="cuda")
        double = _ToyStepWorker._capture(lambda: x.mul_(2))
        accumulate = _ToyStepWorker._capture(lambda: y.add_(x))
        x.fill_(1), y.zero_()
        step = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(step), spec_step_graph.embedding_replays():
            x.add_(1)
            double.replay()
            accumulate.replay()
            x.sub_(3)
        step.instantiate()
        want_x, want_y = torch.ones(8, device="cuda"), torch.zeros(8, device="cuda")
        for _ in range(5):
            step.replay()
            want_x.add_(1).mul_(2)
            want_y.add_(want_x)
            want_x.sub_(3)
        self.assertTrue(torch.equal(x, want_x))
        self.assertTrue(torch.equal(y, want_y))
        self.assertEqual(spec_step_graph.host_reads(step, frozenset()), [])

    def test_a_graph_without_its_template_cannot_be_embedded(self):
        from sglang.srt.speculative import spec_step_graph

        x = torch.ones(8, device="cuda")
        x.mul_(2)
        plain = torch.cuda.CUDAGraph()
        with torch.cuda.graph(plain):
            x.mul_(2)
        step = torch.cuda.CUDAGraph(keep_graph=True)
        with self.assertRaises(spec_step_graph.NotEmbeddable):
            with torch.cuda.graph(step), spec_step_graph.embedding_replays():
                plain.replay()

    def test_host_to_device_copies_are_found(self):
        from sglang.srt.speculative import spec_step_graph

        host = torch.full((4,), 3, dtype=torch.int64, pin_memory=True)
        dev = torch.zeros(4, dtype=torch.int64, device="cuda")
        step = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(step):
            dev.copy_(host, non_blocking=True)
            dev.add_(1)
        self.assertEqual(len(spec_step_graph.host_reads(step, frozenset())), 1)
        self.assertEqual(
            spec_step_graph.host_reads(step, frozenset((host.data_ptr(),))), []
        )


if __name__ == "__main__":
    unittest.main()
