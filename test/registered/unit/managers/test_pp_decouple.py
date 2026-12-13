"""Muse Spark PP4 prefill warmup control, proxy layouts and grouped KV writes."""

import sys
import tempfile
import unittest
from collections import defaultdict, deque
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

import torch

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.distributed.parallel_state import TensorMetadata, _split_tensor_dict
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers import warmup_fill
from sglang.srt.managers.io_struct import (
    BatchTokenizedGenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
    PPProxyTensors,
)
from sglang.srt.model_executor.model_runner import ModelRunnerOutput
from sglang.srt.models.muse_spark import MuseSparkTextForCausalLM
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.common import TypeBasedDispatcher

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# The pack splits 62 layers 15/16/16/15 and captures five DFLASH taps.
_STAGE_BOUNDS = (0, 15, 31, 47, 62)
_TAPS = [1, 16, 30, 44, 59]
_PAGE = 128
_TOKEN = 7


def _model(rank, hidden=6, vocab=11):
    """The actual boot declaration on the same metadata as the loaded model."""
    model = MuseSparkTextForCausalLM.__new__(MuseSparkTextForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=hidden, vocab_size=vocab)
    model.model = SimpleNamespace(
        language_model=SimpleNamespace(
            start_layer=_STAGE_BOUNDS[rank],
            end_layer=_STAGE_BOUNDS[rank + 1],
            pp_group=SimpleNamespace(is_last_rank=rank == 3, world_size=4),
            operator_dtype=torch.bfloat16,
            layers_to_capture=_TAPS,
        )
    )
    model.capture_aux_hidden_states = True
    model.logits_processor = SimpleNamespace(keep_last_hidden_states=False)
    return model


class _Runner:
    def __init__(self, rank):
        self.rank = rank
        self.page_size = _PAGE
        self.dtype = torch.bfloat16
        self.model = _model(rank)
        self.model_config = self.model.config
        self.hisparse_coordinator = None
        self.req_to_token_pool = ReqToTokenPool(
            size=8, row_width=32, device="cpu", enable_memory_saver=False
        )
        layers = range(_STAGE_BOUNDS[rank], _STAGE_BOUNDS[rank + 1])
        self.token_to_kv_pool = SWAKVPool(
            size=3 * _PAGE,
            size_swa=3 * _PAGE,
            page_size=_PAGE,
            dtype=torch.float8_e4m3fn,
            head_num=2,
            head_dim=4,
            swa_attention_layer_ids=[i for i in layers if i % 4 != 1],
            full_attention_layer_ids=[i for i in layers if i % 4 == 1],
            device="cpu",
            enable_alt_stream=False,
            kv_cache_layout="nhd",
        )
        # Full pages 1/2/3 map to sliding-window pages 3/1/2.
        pages = torch.tensor([0, 3, 1, 2])
        loc = torch.arange(4 * _PAGE)
        self.token_to_kv_pool.register_mapping(
            pages[loc // _PAGE] * _PAGE + loc % _PAGE
        )
        self.runner_ids = RunnerIds(
            req_to_token=self.req_to_token_pool.req_to_token,
            token_to_kv_pool_allocator=None,
            token_to_kv_pool=self.token_to_kv_pool,
            page_size=_PAGE,
            device="cpu",
        )
        self.forwards = 0

    def _forward_raw(self, fb, pp_proxy_tensors):
        self.forwards += 1
        t, b = len(fb.input_ids), fb.batch_size
        if self.rank == 3:
            logits = torch.arange(11, dtype=torch.float32).expand(b, -1)
            out = LogitsProcessorOutput(next_token_logits=logits)
        else:
            out = PPProxyTensors(
                {
                    "hidden_states": torch.ones(t, 6),
                    "residual": torch.full((t, 6), 0.5),
                }
            )
        return ModelRunnerOutput(logits_output=out, can_run_graph=False)

    def forward_batch_generation(self, batch, pp_proxy_tensors=None):
        out = self._forward_raw(batch.fb, pp_proxy_tensors).logits_output
        if self.rank < 3:
            return GenerationBatchResult(pp_hidden_states_proxy_tensors=out)
        return GenerationBatchResult(
            logits_output=out, next_token_ids=out.next_token_logits.argmax(dim=-1)
        )


class _Stage(Scheduler):
    """Real run_batch and PP send/receive with CPU storage and an in-memory wire."""

    def __init__(self, rank):
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.transfer_backend = TransferBackend.MOONCAKE
        self.runner = _Runner(rank)
        self.tp_worker = SimpleNamespace(model_runner=self.runner)
        self.model_worker = self.runner
        self.pp_group = SimpleNamespace(
            rank_in_group=rank,
            world_size=4,
            is_first_rank=rank == 0,
            is_last_rank=rank == 3,
        )
        self.queued = []
        self._request_dispatcher = TypeBasedDispatcher(
            [
                (TokenizedGenerateReqInput, self.queued.append),
                (BatchTokenizedGenerateReqInput, self.queued.extend),
            ]
        )
        self.scheduler_stage_metrics = None
        self.forward_sleep_time = None
        self.future_map = None
        self.enable_unified_memory = False
        self.enable_unified_cache_external_linker = False
        self.is_generation = True
        self.attn_dp_enabled = False
        self.attn_tp_group = None
        self.device_module = SimpleNamespace(Event=object)
        self.pp_comm_stream = None
        self.pp_comm_stream_ctx = nullcontext()
        self.launch_event = None
        self._pp_tensor_dict_inbox = defaultdict(deque)
        self._calls = []
        self._set_sampling_launch_state = lambda batch: None
        self._forward_isolation = lambda batch, overlap: nullcontext()

    def _on_step_launch(self, batch):
        self._calls.append("launch")
        return None

    def maybe_send_cached_prefix(self, req, allow_send=True):
        self._calls.append(("prefix", req.rid, allow_send))

    def update_cache_from_scheduler(self, batch, result):
        self._calls.append(("cache", batch.fb.out_cache_loc.tolist()))

    def _poll_timeout_aborts(self):
        return []

    def install(self, **kwargs):
        kwargs.setdefault("off_file", "")
        fill = warmup_fill.WarmupFill(self, token=_TOKEN, **kwargs)
        fill.install()
        self.warmup_fill = fill
        return fill

    def request(self, requested, rid):
        req = SimpleNamespace(
            rid=rid,
            bootstrap_host="decode",
            sampling_params=SimpleNamespace(max_new_tokens=requested, min_new_tokens=0),
        )
        self.init_req_max_new_tokens(req)
        return req

    def batch(self, requests=(1,), *, tokens=9, loc=None, logprob=False):
        reqs = [
            self.request(requested, f"request-{i}")
            for i, requested in enumerate(requests)
        ]
        loc = torch.arange(_PAGE, _PAGE + tokens) if loc is None else loc
        indices = torch.arange(len(reqs))
        seq_lens = torch.full((len(reqs),), tokens)
        fb = SimpleNamespace(
            input_ids=torch.arange(len(loc)),
            batch_size=len(reqs),
            out_cache_loc=loc,
            iteration_ids=self.runner.runner_ids.plan(
                req_pool_indices=indices,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens,
                write_virtual=loc,
            ),
            capture_hidden_mode=CaptureHiddenMode.FULL,
            mm_input_embeds=None,
        )
        return SimpleNamespace(
            fb=fb,
            forward_mode=ForwardMode.EXTEND,
            reqs=reqs,
            return_logprob=logprob,
            return_hidden_states=False,
            extend_num_tokens=len(loc),
            hicache_consumer_index=-1,
            input_ids=fb.input_ids,
            prefill_input_ids_cpu=None,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            extend_logprob_start_lens=[0] * len(reqs),
            extend_lens=[len(loc)] * len(reqs),
        )


def _relay(sender, receiver, output):
    # Exercise the same typed proxy methods and metadata split as the pack uses.
    wire = []

    def send(tensor_dict, **kwargs):
        wire.append(_split_tensor_dict(tensor_dict))
        return []

    def receive(**kwargs):
        meta, tensors = wire.pop()
        it = iter(tensors)
        return {k: next(it) if isinstance(v, TensorMetadata) else v for k, v in meta}

    sender.pp_group.send_tensor_dict = send
    receiver.pp_group.recv_tensor_dict = receive
    sender._pp_send_proxy_to_next_stage(output)
    return receiver._pp_recv_proxy_tensors()


def _generate(rid):
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text=None,
        input_ids=None,
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=None,
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )


class TestWarmupFill(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.topology = published_topology(disable_overlap_schedule=True, pp_size=4)
        cls.topology.__enter__()
        cls.addClassCleanup(cls.topology.__exit__, None, None, None)

    def test_unset_switch_runs_native_scheduler_and_returns_identical_output(self):
        stage = _Stage(0)
        original = stage.run_batch(stage.batch()).pp_hidden_states_proxy_tensors.tensors
        calls = stage._calls.copy()
        stage._calls.clear()
        mapping = stage._request_dispatcher._mapping.copy()
        native_forward = stage.runner._forward_raw
        fill_calls = []

        def capture_fill_calls(frame, event, arg):
            if event == "call" and frame.f_globals is vars(warmup_fill):
                fill_calls.append(frame.f_code.co_name)

        with patch.dict("os.environ") as environ:
            environ.pop("SGLANG_WARMUP_FILL", None)
            original_profiler = sys.getprofile()
            try:
                sys.setprofile(capture_fill_calls)
                stage.init_warmup_fill()
                output = stage.run_batch(
                    stage.batch()
                ).pp_hidden_states_proxy_tensors.tensors
            finally:
                sys.setprofile(original_profiler)
        self.assertEqual(fill_calls, [])
        self.assertIsNone(stage.warmup_fill)
        self.assertNotIn("run_batch", vars(stage))
        self.assertEqual(stage.runner._forward_raw, native_forward)
        self.assertEqual(stage.runner.forwards, 2)
        self.assertEqual(stage._calls, calls)
        self.assertEqual(stage._request_dispatcher._mapping, mapping)
        self.assertEqual(output.keys(), original.keys())
        for name in output:
            self.assertTrue(torch.equal(output[name], original[name]), name)

    def test_eligibility_uses_requested_budget_before_prefill_forces_one(self):
        stage = _Stage(0)
        fill = stage.install()
        for budgets, logprob, skip in [
            ((1,), False, True),
            ((4,), False, False),
            ((1, 4), False, False),
            ((0,), False, False),
            ((None,), False, False),
            ((1, 1), True, False),
        ]:
            with self.subTest(budgets=budgets, logprob=logprob):
                batch = stage.batch(budgets, logprob=logprob)
                self.assertTrue(
                    all(r.sampling_params.max_new_tokens == 1 for r in batch.reqs)
                )
                before = stage.runner.forwards
                result = stage.run_batch(batch).pp_hidden_states_proxy_tensors
                self.assertEqual(warmup_fill.FILL_KEY in result.tensors, skip)
                self.assertEqual(stage.runner.forwards - before, int(not skip))
        self.assertEqual(fill.skipped_batches, 1)

    def test_skip_writes_only_new_full_and_mapped_window_token_rows(self):
        # Two sparse pages, a partial page, and untouched neighbours within each.
        full = torch.tensor([255, 256, 259, 384, 386])
        window = torch.tensor([511, 128, 131, 256, 258])
        for rank in range(4):
            with self.subTest(rank=rank):
                stage = _Stage(rank)
                fill = stage.install()
                kv = stage.runner.token_to_kv_pool
                groups = ((kv.full_kv_pool, full), (kv.swa_kv_pool, window))
                for pool, _ in groups:
                    for buf in pool.k_buffer + pool.v_buffer:
                        buf.fill_(13)
                fb = stage.batch(loc=full).fb
                fill.fake_forward_raw(fb)
                for pool, target in groups:
                    for buf in pool.k_buffer + pool.v_buffer:
                        expected = torch.full_like(buf, 13)
                        expected[target] = 0
                        self.assertTrue(torch.equal(buf, expected))

    def test_late_registered_local_layer_readiness_precedes_any_kv_write(self):
        for rank, layers in enumerate((15, 16, 16, 15)):
            with self.subTest(rank=rank):
                stage = _Stage(rank)
                stage.install()
                kv = stage.runner.token_to_kv_pool
                groups = (kv.full_kv_pool, kv.swa_kv_pool)
                buffers = [
                    buf for pool in groups for buf in pool.k_buffer + pool.v_buffer
                ]
                for buf in buffers:
                    buf.fill_(13)
                waits = []

                def observe_ready(layer):
                    # At each consumer fence every slot must still hold the old bytes.
                    self.assertTrue(all(torch.all(buf == 13) for buf in buffers))
                    waits.append(layer)

                kv.register_layer_transfer_counter(
                    SimpleNamespace(num_layers=layers, wait_until=observe_ready)
                )
                proxy = None if rank == 0 else PPProxyTensors({warmup_fill.FILL_KEY: 1})
                stage.run_batch(stage.batch(), proxy)
                self.assertEqual(waits, list(range(layers)))
                self.assertTrue(all(torch.any(buf == 0) for buf in buffers))

    def test_missing_transferred_tensor_or_invalid_token_refuses_at_boot(self):
        for section in ("get_contiguous_buf_infos", "get_state_buf_infos"):
            with self.subTest(section=section):
                stage = _Stage(1)
                with (
                    patch.object(
                        stage.runner.token_to_kv_pool,
                        section,
                        return_value=([42], [123], [123]),
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    stage.install()
                self.assertNotIn("run_batch", vars(stage))
        stage = _Stage(3)
        with self.assertRaises(ValueError):
            warmup_fill.WarmupFill(stage, "", 11).install()
        stage.runner.model = object()
        with self.assertRaises(RuntimeError):
            stage.install()

    def test_real_pp4_layouts_match_taps_capture_mode_and_fixed_axes(self):
        for rank, tap_count in enumerate((1, 3, 4, 5)):
            model = _model(rank, hidden=8192, vocab=202048)
            model.logits_processor.keep_last_hidden_states = True
            for mode in CaptureHiddenMode:
                tmpl = warmup_fill._Template(
                    model.get_warmup_fill_output_specs(torch.bfloat16, mode)
                )
                for tokens, bs in ((4096, 1), (4095, 2), (8192, 8192)):
                    with self.subTest(rank=rank, mode=mode, tokens=tokens, bs=bs):
                        outputs = {
                            k: tmpl.full(k, tokens, bs, "meta") for k in tmpl.specs
                        }
                        if rank < 3:
                            expected = {
                                "hidden_states": (tokens, 8192),
                                "residual": (tokens, 8192),
                                "dspark_hidden_states": (tokens, tap_count * 8192),
                            }
                        else:
                            expected = {"next_token_logits": (bs, 202048)}
                            if mode.need_capture():
                                expected["hidden_states"] = (
                                    tokens if mode.is_full() else bs,
                                    5 * 8192,
                                )
                            if mode.is_full():
                                expected["last_hidden_states"] = (tokens, 8192)
                        self.assertEqual(
                            {k: tuple(v.shape) for k, v in outputs.items()}, expected
                        )
                        for k, v in outputs.items():
                            self.assertEqual(
                                v.dtype,
                                torch.float32
                                if k == "next_token_logits"
                                else torch.bfloat16,
                            )

    def test_last_stage_capture_and_multimodal_inputs_survive_skipping(self):
        stage = _Stage(3)
        fill = stage.install()
        fb = stage.batch((1, 1), tokens=13).fb
        fb.mm_input_embeds = torch.ones(13, 6)
        for mode, shape in [
            (CaptureHiddenMode.NULL, None),
            (CaptureHiddenMode.LAST, (2, 30)),
            (CaptureHiddenMode.FULL, (13, 30)),
        ]:
            fb.capture_hidden_mode = mode
            output = fill.fake_forward_raw(fb).logits_output
            self.assertEqual(
                None
                if output.hidden_states is None
                else tuple(output.hidden_states.shape),
                shape,
            )
            self.assertIs(output.mm_input_embeds, fb.mm_input_embeds)
            self.assertEqual(
                output.next_token_logits.argmax(dim=-1).tolist(), [_TOKEN, _TOKEN]
            )

    def test_four_stages_armed_after_single_request_prelude_relay_proxies(self):
        stages = [_Stage(rank) for rank in range(4)]
        fills = [stage.install(arm_file="pending", poll_s=3600) for stage in stages]
        for fill in fills:
            self.addCleanup(
                fill.on_ctl, warmup_fill.WarmupFillCtl(kind="off", reason="cleanup")
            )
        for requested, bs, tokens, skipped in [
            (1, 1, 13, False),
            (1, 1, 7, True),
            (1, 2, 11, True),
            (4, 2, 8, False),
        ]:
            if tokens == 7:
                for fill in fills:
                    fill.on_ctl(
                        warmup_fill.WarmupFillCtl(kind="arm", reason="prelude complete")
                    )
            proxy = None
            for rank, stage in enumerate(stages):
                before = stage.runner.forwards
                output = stage.run_batch(
                    stage.batch((requested,) * bs, tokens=tokens), proxy
                )
                self.assertEqual(stage.runner.forwards - before, int(not skipped))
                if rank < 3:
                    proxy = _relay(stage, stages[rank + 1], output)
                    self.assertEqual(warmup_fill.FILL_KEY in proxy.tensors, skipped)
                    if skipped:
                        self.assertTrue(
                            torch.equal(proxy["hidden_states"], torch.zeros(tokens, 6))
                        )
                else:
                    self.assertEqual(
                        output.next_token_ids.tolist(),
                        ([_TOKEN] if skipped else [10]) * bs,
                    )
        self.assertEqual(
            [(f.skipped_batches, f.skipped_tokens) for f in fills], [(2, 18)] * 4
        )

    def test_arm_file_and_557_request_cap_relay_at_the_same_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm = Path(tmp) / "arm"
            stages = [_Stage(i) for i in range(4)]
            fills = []
            for stage in stages:
                fill = stage.install(arm_file=str(arm), max_reqs=557, poll_s=3600)
                self.addCleanup(
                    fill.on_ctl, warmup_fill.WarmupFillCtl(kind="off", reason="cleanup")
                )
                fills.append(fill)
            self.assertFalse(any(fill.active for fill in fills))
            arm.touch()
            fills[0]._poll_control_files()
            controls = stages[0]._poll_timeout_aborts()
            self.assertEqual([m.kind for m in controls], ["arm"])
            for stage in stages:
                for message in controls:
                    stage._request_dispatcher(message)
            self.assertTrue(all(fill.active for fill in fills))
            messages = [
                _generate(HEALTH_CHECK_RID_PREFIX + "idle"),
                BatchTokenizedGenerateReqInput(
                    batch=[_generate(f"req-{i}") for i in range(556)]
                ),
                _generate("req-556"),
            ]
            for rank, (stage, fill) in enumerate(zip(stages, fills)):
                with self.subTest(rank=rank):
                    for message in messages:
                        stage._request_dispatcher(message)
                    self.assertEqual(fill.reqs_after_arm, 557)
                    self.assertTrue(fill.active)
                    stage._request_dispatcher(_generate("req-557"))
                    self.assertEqual(fill.reqs_after_arm, 558)
                    self.assertFalse(fill.active)
                    self.assertEqual(len(stage.queued), 559)

    def test_in_flight_proxy_finishes_after_off_and_next_batch_resumes_real_forward(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            off = Path(tmp) / "off"
            stages = [_Stage(i) for i in range(4)]
            fills = [stage.install(off_file=str(off), poll_s=3600) for stage in stages]
            for fill in fills:
                self.addCleanup(
                    fill.on_ctl, warmup_fill.WarmupFillCtl(kind="off", reason="cleanup")
                )
            # PP0 already sent this warmup, downstream stages receive OFF before running it.
            output = stages[0].run_batch(stages[0].batch())
            off.touch()
            fills[0]._poll_control_files()
            controls = stages[0]._poll_timeout_aborts()
            self.assertEqual([m.kind for m in controls], ["off"])
            for stage, fill in zip(stages, fills):
                stage._request_dispatcher(controls[0])
                fill.on_ctl(
                    warmup_fill.WarmupFillCtl(kind="arm", reason="attempt re-arm")
                )
                self.assertFalse(fill.active)
            for rank in range(1, 4):
                proxy = _relay(stages[rank - 1], stages[rank], output)
                output = stages[rank].run_batch(stages[rank].batch(), proxy)
            self.assertEqual(output.next_token_ids.tolist(), [_TOKEN])
            self.assertEqual([s.runner.forwards for s in stages], [0] * 4)
            for i in range(2):
                proxy = None
                for rank, stage in enumerate(stages):
                    output = stage.run_batch(stage.batch(), proxy)
                    if rank < 3:
                        proxy = _relay(stage, stages[rank + 1], output)
                        self.assertNotIn(warmup_fill.FILL_KEY, proxy.tensors)
                self.assertEqual(output.next_token_ids.tolist(), [10])
                self.assertEqual([s.runner.forwards for s in stages], [i + 1] * 4)

    def test_class_level_plugin_installed_after_fill_still_observes_both_paths(self):
        stage = _Stage(0)
        stage.install()
        before = []
        original = Scheduler.run_batch

        def plugin(scheduler, batch, pp_proxy_tensors=None):
            before.append(scheduler.runner.forwards)
            return original(scheduler, batch, pp_proxy_tensors)

        with patch.object(Scheduler, "run_batch", plugin):
            stage.run_batch(stage.batch((1,)))
            stage.run_batch(stage.batch((4,)))
        self.assertEqual(before, [0, 0])
        self.assertEqual(stage.runner.forwards, 1)


if __name__ == "__main__":
    unittest.main()
