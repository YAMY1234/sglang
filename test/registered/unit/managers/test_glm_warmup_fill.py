import builtins
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.distributed.parallel_state import _split_tensor_dict
from sglang.srt.managers import warmup_fill
from sglang.srt.managers.io_struct import (
    BatchTokenizedGenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.scheduler import Scheduler as EngineScheduler
from sglang.srt.managers.utils import HEALTH_CHECK_RID_PREFIX
from sglang.srt.managers.warmup_fill import FILL_KEY, WarmupFill, WarmupFillCtl
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def batch(*limits, mode=ForwardMode.EXTEND, logprob=False):
    return SimpleNamespace(
        reqs=[
            SimpleNamespace(sampling_params=SimpleNamespace(max_new_tokens=n))
            for n in limits
        ],
        forward_mode=mode,
        return_logprob=logprob,
        input_ids=SimpleNamespace(shape=(7,)),
    )


def request(rid):
    return Mock(spec=TokenizedGenerateReqInput, rid=rid)


class Receiver:
    def recv_requests(self, local_reqs=None):
        return list(local_reqs or ())


class Runner:
    def __init__(self):
        self.calls = []

    def _forward_raw(self, forward_batch, pp_proxy_tensors):
        self.calls.append((forward_batch, pp_proxy_tensors))
        return SimpleNamespace(tensors={"native": True})


class Scheduler:
    def __init__(self, rank):
        self.tp_worker = SimpleNamespace(model_runner=Runner())
        self.pp_group = SimpleNamespace(
            rank_in_group=rank, is_first_rank=rank == 0, is_last_rank=rank == 3
        )
        self._request_dispatcher = SimpleNamespace(_mapping={}, _mro_cache={})
        self.request_receiver = Receiver()
        self.internal_state = SimpleNamespace(
            get_internal_state=lambda req: SimpleNamespace(internal_state={})
        )

    def run_batch(self, batch, pp_proxy_tensors=None):
        # Represents the target call inside the real EAGLE worker.
        output = self.tp_worker.model_runner._forward_raw(batch, pp_proxy_tensors)
        return SimpleNamespace(pp_hidden_states_proxy_tensors=output)

    def dispatch(self, inputs):
        for req in inputs:
            if isinstance(req, WarmupFillCtl):
                self._request_dispatcher._mapping[type(req)](req)


def stage(rank, arm="", off="", cap=0):
    sched = Scheduler(rank)
    kv = Mock()
    output = SimpleNamespace(make=lambda fb: SimpleNamespace(tensors={"fake": True}))
    fill = WarmupFill(sched, kv, output, arm, off, cap)
    fill.install()
    return sched, fill


class TestWarmupFill(unittest.TestCase):
    def test_only_nonempty_one_token_extend_without_logprobs(self):
        self.assertTrue(WarmupFill.eligible(batch(1, 1)))
        for other in (batch(), batch(2), batch(1, 2), batch(1, logprob=True)):
            self.assertFalse(WarmupFill.eligible(other))
        for mode in ForwardMode:
            if mode != ForwardMode.EXTEND:
                self.assertFalse(WarmupFill.eligible(batch(1, mode=mode)), mode)

    def test_four_stages_relay_only_pp0s_decision(self):
        stages = [stage(rank) for rank in range(4)]
        for current, skipped in [(batch(1, 1), True), (batch(1, 2), False)]:
            proxy = None
            for rank, (sched, fill) in enumerate(stages):
                result = sched.run_batch(current, proxy)
                if proxy is not None:
                    self.assertNotIn(FILL_KEY, proxy.tensors)
                proxy = result.pp_hidden_states_proxy_tensors
                # SGLang sends scalar fields in the existing tensor-dict metadata.
                metadata, _ = _split_tensor_dict(proxy.tensors)
                self.assertEqual((FILL_KEY, 1) in metadata, skipped and rank < 3)
                self.assertIn("fake" if skipped else "native", proxy.tensors)
                self.assertFalse(fill.skip_now)
        for sched, fill in stages:
            self.assertEqual(fill.skipped_batches, 1)
            self.assertEqual(fill.skipped_tokens, 7)
            self.assertEqual(fill.decision_mismatch, 0)
            self.assertEqual(len(fill.runner.calls), 1)
            fill.kv.zero.assert_called_once()

    def test_follower_uses_wire_tag_even_when_local_eligibility_differs(self):
        sched, fill = stage(1)
        untagged = SimpleNamespace(tensors={})
        self.assertIn(
            "native",
            sched.run_batch(batch(1), untagged).pp_hidden_states_proxy_tensors.tensors,
        )
        tagged = SimpleNamespace(tensors={FILL_KEY: 1})
        self.assertIn(
            "fake",
            sched.run_batch(batch(2), tagged).pp_hidden_states_proxy_tensors.tensors,
        )
        self.assertEqual(fill.decision_mismatch, 2)

    def test_files_arm_and_restore_native_methods_on_every_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm, off = Path(tmp) / "arm", Path(tmp) / "off"
            stages = [stage(rank, arm, off, cap=270) for rank in range(4)]
            sched0, fill0 = stages[0]
            sched0.run_batch(batch(1))
            self.assertEqual(fill0.skipped_batches, 0)
            arm.touch()
            incoming = sched0.request_receiver.recv_requests()
            self.assertEqual([ctl.kind for ctl in incoming], ["arm"])
            for sched, _ in stages:
                sched.dispatch(pickle.loads(pickle.dumps(incoming)))

            # PP0 sends a tagged batch. Deliver OFF before the proxy to simulate
            # independent progress on the request and activation channels.
            proxy = sched0.run_batch(batch(1)).pp_hidden_states_proxy_tensors
            off.touch()
            with patch.object(
                warmup_fill.time, "monotonic", return_value=fill0.next_poll
            ):
                cutoff = sched0.request_receiver.recv_requests()
            self.assertEqual(cutoff[0].skipped_batches, 1)
            for sched, _ in stages:
                sched.dispatch(cutoff)
            self.assertTrue(fill0.off)
            for sched, fill in stages[1:]:
                self.assertFalse(fill.off)
                proxy = sched.run_batch(batch(1), proxy).pp_hidden_states_proxy_tensors

            for sched, fill in stages:
                self.assertTrue(fill.off)
                self.assertEqual(fill.skipped_batches, 1)
                self.assertEqual(fill.decision_mismatch, 0)
                self.assertNotIn("run_batch", vars(sched))
                self.assertNotIn("_forward_raw", vars(fill.runner))
                self.assertNotIn("recv_requests", vars(sched.request_receiver))
                sched.dispatch(incoming)
                native = sched.run_batch(
                    batch(1)
                ).pp_hidden_states_proxy_tensors.tensors
                self.assertEqual(native, {"native": True})
                self.assertEqual(fill.skipped_batches, 1)
                state = sched.internal_state.get_internal_state(None).internal_state
                self.assertTrue(state["warmup_fill"]["off"])

    def test_cap_counts_batched_requests_once_excluding_health(self):
        sched, fill = stage(0, cap=2)
        receive = sched.request_receiver.recv_requests
        health = request(HEALTH_CHECK_RID_PREFIX + "1")
        group = Mock(spec=BatchTokenizedGenerateReqInput, batch=[health, request("a")])
        sched.dispatch(receive(local_reqs=[group, request("b")]))
        self.assertEqual(fill.requests, 2)
        for _ in range(2):
            sched.run_batch(batch(1))  # Two chunks of the same warm-up request.
        self.assertEqual(fill.requests, 2)
        incoming = receive(local_reqs=[health, request("profile")])
        self.assertEqual(incoming[0].requests, 3)
        sched.dispatch(incoming)
        self.assertTrue(fill.off)
        self.assertEqual(fill.off_reason, "SGLANG_WARMUP_FILL_MAX_REQS")
        self.assertEqual(
            sched.run_batch(batch(1)).pp_hidden_states_proxy_tensors.tensors,
            {"native": True},
        )

    def test_enabled_boot_wraps_only_target_and_resolves_printable_token(self):
        native = Scheduler(0)
        native.disaggregation_mode = DisaggregationMode.PREFILL
        native.tokenizer = Mock()
        native.tokenizer.encode.return_value = [32]
        runner = native.tp_worker.model_runner
        draft = Runner()
        native.model_worker = SimpleNamespace(draft_runner=draft)
        with (
            patch.dict(os.environ, {"SGLANG_WARMUP_FILL": "1"}, clear=True),
            patch("sglang.srt.managers.warmup_fill_kv.GLMWarmupKV") as kv,
            patch("sglang.srt.managers.warmup_fill_output.GLMWarmupOutput") as output,
        ):
            EngineScheduler.init_warmup_fill(native)
        kv.assert_called_once_with(runner)
        output.assert_called_once_with(runner, token=32)
        native.tokenizer.encode.assert_called_once_with("A", add_special_tokens=False)
        self.assertIn("run_batch", vars(native))
        self.assertIn("_forward_raw", vars(runner))
        self.assertNotIn("_forward_raw", vars(draft))

    def test_disabled_boot_preserves_method_identity_and_never_imports_fill(self):
        native = object.__new__(EngineScheduler)
        runner = object.__new__(ModelRunner)
        native.tp_worker = SimpleNamespace(model_runner=runner)
        for switch, role, expected in [
            (None, DisaggregationMode.PREFILL, False),
            ("0", DisaggregationMode.PREFILL, False),
            ("1", DisaggregationMode.DECODE, False),
            ("1", DisaggregationMode.PREFILL, True),
        ]:
            native.disaggregation_mode = role
            with (
                patch.dict(os.environ, clear=True),
                patch.object(
                    builtins, "__import__", wraps=builtins.__import__
                ) as importer,
                patch.object(warmup_fill, "install") as install,
            ):
                if switch is not None:
                    os.environ["SGLANG_WARMUP_FILL"] = switch
                EngineScheduler.init_warmup_fill(native)
                imports = [args.args[0] for args in importer.call_args_list]
                self.assertEqual(warmup_fill.__name__ in imports, expected)
                self.assertEqual(install.called, expected)
            self.assertIs(native.run_batch.__func__, EngineScheduler.run_batch)
            self.assertIs(runner._forward_raw.__func__, ModelRunner._forward_raw)
            self.assertNotIn("run_batch", vars(native))
            self.assertNotIn("_forward_raw", vars(runner))


if __name__ == "__main__":
    unittest.main()
