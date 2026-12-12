from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.managers.schedule_batch import FINISH_ABORT, ReqKvInfo
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class _Req:
    def __init__(self, *, inflight_middle_chunks: int, allocated: bool = True):
        self.rid = "aborted-prefill"
        self.cache_request_handle = CacheRequestHandle(self.rid, 0)
        self.inflight_middle_chunks = inflight_middle_chunks
        self.kv = ReqKvInfo(
            req_pool_idx=1 if allocated else None,
            kv_allocated_len=1 if allocated else 0,
            mamba_pool_idx=object() if allocated else None,
        )
        self.metadata_buffer_index = 7 if allocated else -1
        self.pending_bootstrap = allocated
        self.disagg_kv_sender = Mock()
        self.to_finish = FINISH_ABORT() if allocated else None
        self.finished_reason = None if allocated else FINISH_ABORT()
        self.discard_output_reason = None
        self.return_logprob = False
        self.return_sampling_mask = False
        self.grammar = None
        self.output_ids = []
        self.origin_input_ids = list(range(100))
        self.extend_end = None
        self.time_stats = SimpleNamespace(
            set_prefill_finished_time=Mock(),
            set_last_chunked_prefill_finish_time=Mock(),
            set_completion_time=Mock(),
        )

    def finished(self):
        return self.finished_reason is not None

    def update_finish_state(self):
        self.finished_reason = self.to_finish
        self.to_finish = None


class _Scheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self):
        self.batch_result_processor = SimpleNamespace(
            snapshot_auxiliary_output_starts=Mock(return_value=[]),
            move_logprobs_to_cpu=Mock(),
            consume_auxiliary_output=Mock(),
        )
        self.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
        self.tree_cache = Mock()
        self.disagg_prefill_inflight_queue = []
        self.disagg_prefill_pending_chunk_rids = {"aborted-prefill"}
        self.send_kv_chunk = Mock()
        self.output_streamer = Mock()
        self.metrics_reporter = SimpleNamespace(report_prefill_stats=Mock())
        self.maybe_send_health_check_signal = Mock()
        self.req_to_metadata_buffer_idx_allocator = Mock()
        self.enable_hicache_storage = True
        self.chunked_req = None
        self._pp_pd_local_placeholder = False


def _batch(req):
    return SimpleNamespace(
        reqs=[req],
        spec_info=None,
        prefill_stats=None,
        dp_cooperation_info=None,
    )


def _result():
    return GenerationBatchResult(next_token_ids=torch.tensor([11]))


def _free_req(req, _tree_cache, *, checkpoint):
    assert checkpoint is False
    req.kv.req_pool_idx = None
    req.kv.mark_kv_released()
    req.kv.mamba_pool_idx = None


class TestPrefillCompleteResult(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="prefill_complete"
        )
        override.install()
        self.addCleanup(override.restore)

    @patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache")
    def test_ready_observes_accepted_token_and_speculative_sidecars(self, cache):
        scheduler = _Scheduler()
        scheduler.spec_algorithm = SimpleNamespace(is_eagle=lambda: True)
        req = _Req(inflight_middle_chunks=0)
        req.to_finish = None
        req.time_stats.set_prefill_transfer_queue_entry_time = Mock()
        draft = SimpleNamespace(
            hidden_states=torch.tensor([[1.0, 2.0]]),
            topk_p=torch.tensor([[0.75, 0.25]]),
            topk_index=torch.tensor([[3, 4]]),
            dsa_topk_indices=torch.tensor([[5, 6]]),
        )
        batch = _batch(req)
        batch.spec_info = draft
        result = GenerationBatchResult(
            next_token_ids=torch.tensor([11]), next_draft_input=draft
        )
        observed = []

        def ready():
            observed.append(
                (
                    list(req.output_ids),
                    req.hidden_states_tensor.tolist(),
                    req.output_dsa_topk_indices.tolist(),
                    req in scheduler.disagg_prefill_inflight_queue,
                )
            )

        req.disagg_kv_sender.mark_prefill_complete.side_effect = ready
        scheduler.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(observed, [([11], [1.0, 2.0], [5, 6], True)])
        self.assertTrue(req.pending_bootstrap)
        scheduler.send_kv_chunk.assert_not_called()

    @patch("sglang.srt.disaggregation.prefill.release_kv_cache", side_effect=_free_req)
    def test_aborted_final_result_never_publishes_ready(self, release):
        scheduler = _Scheduler()
        req = _Req(inflight_middle_chunks=0)
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertTrue(req.finished())
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [])
        req.disagg_kv_sender.mark_prefill_complete.assert_not_called()

    @patch("sglang.srt.disaggregation.prefill.should_force_retry", return_value=True)
    def test_discarded_attempt_never_publishes_ready(self, force_retry):
        scheduler = _Scheduler()
        req = _Req(inflight_middle_chunks=0)
        req.to_finish = None
        retried = []
        scheduler.optimistic_release_and_requeue = lambda r: retried.append(r)
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertEqual(retried, [req])
        self.assertEqual(req.output_ids, [])
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [])
        req.disagg_kv_sender.mark_prefill_complete.assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


class TestEarlySentLastChunkResult(CustomTestCase):
    """SGLANG_PP_PD_PREFILL_EARLY_SEND: a PP stage already sent the last chunk when
    its forward completed; the result still records the request but sends nothing."""

    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        )
        override.install()
        self.addCleanup(override.restore)

    @patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache")
    def test_result_skips_the_early_sent_send(self, checkpoint):
        for early_sent in (True, False):
            with self.subTest(early_sent=early_sent):
                scheduler = _Scheduler()
                del scheduler.send_kv_chunk  # the real one, over a stub transfer
                scheduler._send_kv_chunk = Mock()
                scheduler.kv_checksum_computer = None
                req = _Req(inflight_middle_chunks=0)
                req.to_finish = None
                req.pending_bootstrap = False
                req.bootstrap_room = 5
                req.time_stats.set_prefill_transfer_queue_entry_time = Mock()
                order = []
                status = SimpleNamespace(
                    get=lambda room: order.append("transfer ended") or KVPoll.Success
                )
                req.disagg_kv_sender.kv_mgr = SimpleNamespace(
                    request_status=status, _staging_outstanding={}
                )
                scheduler.disagg_prefill_early_sent_rids = (
                    {req.rid} if early_sent else set()
                )
                # Its transfer must have ended before the checkpoint can dedupe:
                # the PP loop settles the batch's early sends first.
                checkpoint.side_effect = lambda *a: order.append("checkpoint")
                batch = _batch(req)
                scheduler._pp_pd_settle_early_sends(batch)
                scheduler.process_batch_result_disagg_prefill(batch, _result())
                self.assertEqual(req.output_ids, [11])
                self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])
                self.assertEqual(scheduler.disagg_prefill_early_sent_rids, set())
                if early_sent:
                    self.assertEqual(order[:2], ["transfer ended", "checkpoint"])
                    scheduler._send_kv_chunk.assert_not_called()
                else:
                    self.assertEqual(order, ["checkpoint"])
                    scheduler._send_kv_chunk.assert_called_once_with(
                        req, last_chunk=True, end_idx=None, send_aux=True
                    )


class TestFencedLastChunkResult(CustomTestCase):
    """SGLANG_PP_PD_FENCE_TRANSFER_READS: the result sends the last chunk from the rows its
    own forward wrote, before the checkpoint's dedup can rebind them to another writer's."""

    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        )
        override.install()
        self.addCleanup(override.restore)

    def test_fenced_last_chunk_is_sent_before_its_checkpoint(self):
        for fenced in (False, True):
            with self.subTest(fenced=fenced):
                scheduler = _Scheduler()
                req = _Req(inflight_middle_chunks=0)
                req.to_finish = None
                req.pending_bootstrap = False
                req.time_stats.set_prefill_transfer_queue_entry_time = Mock()
                if fenced:
                    # The PP launch stamps a request only with the switch on.
                    req.disagg_forward_event = object()
                order = []
                scheduler.checkpoint_disagg_prefill = lambda r, **kwargs: order.append(
                    ("checkpoint", kwargs)
                )
                scheduler.send_kv_chunk.side_effect = lambda r, **kwargs: order.append(
                    ("send", kwargs)
                )
                scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
                send = ("send", {"last_chunk": True})
                self.assertEqual(
                    order,
                    [send, ("checkpoint", {"defer_frees": True})]
                    if fenced
                    else [("checkpoint", {}), send],
                )
                self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])


class TestSelectedReadRetry(CustomTestCase):
    """A rejected selected read is quarantined until the old attempt drains."""

    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="prefill_complete"
        )
        override.install()
        self.addCleanup(override.restore)

    def request(self, middle=0):
        req = _Req(inflight_middle_chunks=middle)
        req.to_finish = None
        req.grammar = Mock()
        req.time_stats.set_prefill_transfer_queue_entry_time = Mock()
        return req

    def test_failed_result_excludes_token_grammar_checkpoint_and_sends(self):
        scheduler = _Scheduler()
        scheduler.checkpoint_disagg_prefill = Mock()
        req = self.request()
        self.assertEqual(scheduler.begin_atrium_read_retry(req, "counter"), 1)
        self.assertEqual(scheduler.begin_atrium_read_retry(req, "counter"), 1)
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertEqual(req.output_ids, [])
        req.grammar.accept_token.assert_not_called()
        scheduler.checkpoint_disagg_prefill.assert_not_called()
        scheduler.send_kv_chunk.assert_not_called()
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])
        req.disagg_kv_sender.begin_atrium_retry.assert_called_once_with(1, "counter")
        # Failed reads before decode allocation still request the native room.
        req.disagg_kv_sender.mark_prefill_complete.assert_called_once_with()
        scheduler.output_streamer.stream_output.assert_not_called()

    def test_stage_release_compatibility_is_checked_before_admission(self):
        from sglang.srt.environ import envs

        scheduler = _Scheduler()
        scheduler._atrium_read_recovery = True
        for policy in ("prefill_complete", "early"):
            override = get_context().override_server_args(
                disaggregation_decode_allocation_policy=policy
            )
            override.install()
            self.addCleanup(override.restore)
            with self.subTest(allocation_policy=policy), envs.SGLANG_PP_PD_STAGE_RELEASE.override(True):
                if policy == "prefill_complete":
                    SchedulerPPMixin._pp_init_stage_release(scheduler, True)
                    self.assertFalse(scheduler._pp_stage_release)
                else:
                    with self.assertRaisesRegex(
                        RuntimeError, "selected-read recovery requires all-stage PP release"
                    ):
                        SchedulerPPMixin._pp_init_stage_release(scheduler, True)
                    self.assertTrue(scheduler._pp_stage_release)
                # Compatibility validation does not change the user's setting.
                self.assertTrue(envs.SGLANG_PP_PD_STAGE_RELEASE.get())
                self.assertEqual(scheduler.disagg_prefill_inflight_queue, [])

    def test_failed_middle_result_keeps_native_chunk_schedule(self):
        scheduler = _Scheduler()
        req = self.request(middle=2)
        scheduler.chunked_req = req
        scheduler.begin_atrium_read_retry(req, "transfer")
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertIs(scheduler.chunked_req, req)
        self.assertEqual(req.inflight_middle_chunks, 1)
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [])
        req.disagg_kv_sender.mark_prefill_complete.assert_not_called()
        scheduler.send_kv_chunk.assert_not_called()
        self.assertEqual(req.output_ids, [])

    @patch("sglang.srt.disaggregation.prefill.release_kv_cache", side_effect=_free_req)
    def test_native_consumer_errors_without_a_selected_read_still_abort(self, release):
        for rejection in ("sampling mask", "grammar"):
            with self.subTest(rejection=rejection):
                scheduler = _Scheduler()
                req = self.request()
                req.pending_bootstrap = False
                req.time_stats.trace_ctx = Mock()
                result = _result()
                if rejection == "grammar":
                    req.grammar.accept_token.side_effect = ValueError("rejected token")
                else:
                    req.return_sampling_mask = True
                    result.logits_output = SimpleNamespace(
                        sampling_mask_output=None,
                        next_token_sampling_mask_status=[1],
                    )
                    scheduler.batch_result_processor.get_sampling_mask_finish_reason = (
                        Mock(return_value=FINISH_ABORT("invalid sampling mask"))
                    )
                scheduler.process_batch_result_disagg_prefill(_batch(req), result)
                self.assertFalse(req.kv.holds_kv)
                self.assertIsInstance(req.finished_reason, FINISH_ABORT)
                self.assertEqual(scheduler.disagg_prefill_inflight_queue, [])
                req.disagg_kv_sender.begin_atrium_retry.assert_not_called()
                req.disagg_kv_sender.abort.assert_called_once_with()
                scheduler.output_streamer.stream_output.assert_called_once()

    def test_auxiliary_output_commits_only_the_healthy_peer(self):
        scheduler = _Scheduler()
        scheduler.checkpoint_disagg_prefill = Mock()
        bad, good = self.request(), self.request()
        bad.rid, good.rid = "bad", "good"
        bad.finished_len = good.finished_len = None
        scheduler.begin_atrium_read_retry(bad, "owner")
        processor = scheduler.batch_result_processor
        processor.snapshot_auxiliary_output_starts = (
            SchedulerBatchResultProcessor.snapshot_auxiliary_output_starts
        )
        processor.consume_auxiliary_output = (
            SchedulerBatchResultProcessor.consume_auxiliary_output
        )
        auxiliary = Mock()
        batch = _batch(bad)
        batch.reqs = [bad, good]
        result = GenerationBatchResult(
            next_token_ids=torch.tensor([11, 12]), auxiliary_host_output=auxiliary
        )
        scheduler.process_batch_result_disagg_prefill(batch, result)
        commits = auxiliary.consume.call_args.args[1]
        self.assertIsNone(commits[0])
        self.assertEqual(commits[1].token_ids, (12,))
        self.assertEqual(bad.output_ids, [])
        self.assertEqual(good.output_ids, [12])
        bad.grammar.accept_token.assert_not_called()
        good.grammar.accept_token.assert_called_once_with(12)
        scheduler.checkpoint_disagg_prefill.assert_called_once_with(good)

    def test_retry_early_send_settle_never_waits(self):
        scheduler = _Scheduler()
        req = self.request()
        scheduler.disagg_prefill_early_sent_rids = {req.rid}
        scheduler.begin_atrium_read_retry(req, "consumer")
        with patch("sglang.srt.disaggregation.prefill.time.sleep") as sleep:
            self.assertTrue(scheduler._settle_early_sent_last_chunk(req))
        sleep.assert_not_called()
        self.assertEqual(scheduler.disagg_prefill_early_sent_rids, {req.rid})

    def test_all_eight_stages_wait_for_drain_before_retiring_pages(self):
        schedulers = [_Scheduler() for _ in range(8)]
        for stage, scheduler in enumerate(schedulers):
            req = self.request()
            req.pending_bootstrap = False
            scheduler.disagg_prefill_inflight_queue = [req]
            scheduler.atrium_read_retry_ready = Mock(return_value=stage != 7)
            req.disagg_kv_sender.atrium_retry_ready.return_value = stage != 3
            scheduler.finish_atrium_read_retry = Mock()
            scheduler.process_disagg_prefill_inflight_queue(
                pp_consensus_polls=[KVPoll.Retry]
            )
            scheduler.finish_atrium_read_retry.assert_not_called()
            self.assertTrue(req.kv.holds_kv)
            self.assertEqual(req.metadata_buffer_index, 7)
            self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])
            self.assertEqual(
                req.disagg_kv_sender.mark_atrium_retry_ready.call_count,
                0 if stage in (3, 7) else 1,
            )
        for scheduler in schedulers:
            req = scheduler.disagg_prefill_inflight_queue[0]
            scheduler.atrium_read_retry_ready.return_value = True
            req.disagg_kv_sender.atrium_retry_ready.return_value = True
            scheduler.process_disagg_prefill_inflight_queue(
                pp_consensus_polls=[KVPoll.Retry]
            )
            scheduler.finish_atrium_read_retry.assert_not_called()
        for scheduler in schedulers:
            req = scheduler.disagg_prefill_inflight_queue[0]
            scheduler.process_disagg_prefill_inflight_queue(
                pp_consensus_polls=[KVPoll.RetryReady]
            )
            scheduler.finish_atrium_read_retry.assert_called_once_with(req)
            self.assertEqual(scheduler.disagg_prefill_inflight_queue, [])

    def test_pending_bootstrap_progresses_without_sending_bad_kv(self):
        scheduler = _Scheduler()
        req = self.request()
        scheduler.disagg_prefill_inflight_queue = [req]
        scheduler.disagg_prefill_bootstrap_queue = Mock()
        sender = req.disagg_kv_sender
        sender.atrium_retry_bootstrapped.return_value = False
        scheduler.process_disagg_prefill_inflight_queue(
            pp_consensus_polls=[KVPoll.Retry]
        )
        scheduler.disagg_prefill_bootstrap_queue.finalize_bootstrap.assert_not_called()
        sender.atrium_retry_ready.assert_not_called()
        sender.atrium_retry_bootstrapped.return_value = True

        def finalize(r):
            r.pending_bootstrap = False
            return True

        scheduler.disagg_prefill_bootstrap_queue.finalize_bootstrap.side_effect = finalize
        scheduler.process_disagg_prefill_inflight_queue(
            pp_consensus_polls=[KVPoll.Retry]
        )
        scheduler.disagg_prefill_bootstrap_queue.finalize_bootstrap.assert_called_once_with(req)
        sender.mark_atrium_retry_ready.assert_called_once_with(1)
        scheduler.send_kv_chunk.assert_not_called()

    def test_legacy_ring_unions_failure_and_intersects_eight_stage_readiness(self):
        schedulers = [_Scheduler() for _ in range(8)]
        reqs = [self.request() for _ in schedulers]
        for scheduler, req in zip(schedulers, reqs):
            scheduler.disagg_prefill_inflight_queue = [req]
        schedulers[5].begin_atrium_read_retry(reqs[5], "counter")
        reqs[5]._atrium_read_retry_ready = True
        combine = SchedulerPPMixin._pp_prefill_retry_consensus
        payload = [reqs[0].rid]
        for scheduler in schedulers[1:]:
            payload = combine(scheduler, [reqs[0].rid], payload)
        self.assertEqual(payload["retry"], {reqs[0].rid: 1})
        self.assertEqual(payload["ready"], [])
        self.assertEqual(payload["done"], [])
        for scheduler, req in zip(schedulers, reqs):
            scheduler.begin_atrium_read_retry(req, "peer")
            req._atrium_read_retry_ready = True
        reqs[7]._atrium_read_retry_ready = False
        payload = combine(schedulers[0], [])
        for scheduler in schedulers[1:]:
            payload = combine(scheduler, [], payload)
        self.assertEqual(payload["ready"], [])
        reqs[7]._atrium_read_retry_ready = True
        payload = combine(schedulers[0], [])
        for scheduler in schedulers[1:]:
            payload = combine(scheduler, [], payload)
        self.assertEqual(payload["ready"], [reqs[0].rid])

    def test_legacy_ring_cannot_finish_from_local_ready_or_repeat_old_decision(self):
        scheduler = _Scheduler()
        req = self.request()
        req.pending_bootstrap = False
        scheduler.disagg_prefill_inflight_queue = [req]
        scheduler.begin_atrium_read_retry(req, "counter")
        scheduler.finish_atrium_read_retry = Mock()
        scheduler.process_disagg_prefill_inflight_queue(
            rids_to_check=[], pp_consensus_polls=[KVPoll.RetryReady]
        )
        scheduler.finish_atrium_read_retry.assert_not_called()
        # The old decision still travelling in the native ring must not start
        # another retry when the same RID's cold forward is already inflight.
        del req._atrium_read_retry
        scheduler.process_disagg_prefill_inflight_queue(
            rids_to_check={"done": [], "retry": {req.rid: 1}, "ready": [req.rid]},
            pp_consensus_polls=[KVPoll.Transferring],
        )
        scheduler.finish_atrium_read_retry.assert_not_called()
        self.assertEqual(req._atrium_read_attempt, 1)
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])

    def test_relay_ignores_old_retry_states_after_cold_replay(self):
        for stale_poll in (KVPoll.Retry, KVPoll.RetryReady):
            with self.subTest(stale_poll=stale_poll):
                scheduler = _Scheduler()
                req = self.request()
                req.pending_bootstrap = False
                scheduler.begin_atrium_read_retry(req, "counter")
                del req._atrium_read_retry
                del req._atrium_read_retry_ready
                scheduler._atrium_read_retries.clear()
                scheduler.disagg_prefill_inflight_queue = [req]
                scheduler.finish_atrium_read_retry = Mock()
                scheduler.process_disagg_prefill_inflight_queue(
                    pp_consensus_polls=[stale_poll]
                )
                req.disagg_kv_sender.begin_atrium_retry.assert_called_once_with(1, "counter")
                req.disagg_kv_sender.mark_atrium_retry_ready.assert_not_called()
                scheduler.finish_atrium_read_retry.assert_not_called()
                self.assertEqual(req._atrium_read_attempt, 1)
                self.assertFalse(hasattr(req, "_atrium_read_retry"))
                self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])
                self.assertTrue(req.kv.holds_kv)

    @patch("sglang.srt.disaggregation.prefill.release_kv_cache", side_effect=_free_req)
    def test_cold_restart_clears_prior_output_and_preserves_metadata(self, release):
        scheduler = _Scheduler()
        scheduler.waiting_queue = []
        scheduler.processed_tokens_counter = 9
        req = self.request()
        req.pending_bootstrap = False
        req.output_ids = [11]
        req.disagg_decode_prefix_len = 0
        req.reset_for_retract = Mock()
        req.advance_cache_request_handle = Mock()
        req.time_stats.reset_prefill_retry_time = Mock()
        req.time_stats.set_wait_queue_entry_time = Mock()
        scheduler.begin_atrium_read_retry(req, "generation")
        scheduler.finish_atrium_read_retry(req)
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(req.metadata_buffer_index, 7)
        self.assertEqual(list(req.output_ids), [])
        req.grammar.rollback.assert_called_once_with(1)
        self.assertFalse(req.grammar.finished)
        self.assertIsNone(req.finished_reason)
        self.assertIsNone(req.to_finish)
        self.assertIsNone(req.discard_output_reason)
        self.assertEqual(scheduler.waiting_queue, [req])
        req.disagg_kv_sender.finish_atrium_retry.assert_called_once_with(1)
        self.assertFalse(hasattr(req, "_atrium_read_retry"))
        self.assertEqual(scheduler._atrium_read_retries, {})

    def test_pp8_scheduler_transport_recovery_and_cold_decode_are_one_protocol(self):
        """Run both native PP consensus paths through the real retry transport.

        Only distributed communication, KV/metadata DMA, and the allocator are
        simulated. Scheduler result/retry methods, request reset, sender cursor,
        FIFO worker, drain control, completion parser, and decode tracker are real.
        """
        import threading
        from collections import deque
        from itertools import product

        import numpy as np
        from test_mooncake_deferred_kv_release import (
            DECODE_IP,
            DECODE_PORT,
            ROOM,
            TestMooncakeSelectedReadRetry,
        )
        from test_receiver_connection_pool import _manager as decode_manager

        from sglang.srt.disaggregation.common.conn import CommonKVSender
        from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
        from sglang.srt.disaggregation.utils import DisaggregationMode
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        class CoupledScheduler(_Scheduler, SchedulerPPMixin):
            pass

        class ReplicatedStatus(dict):
            def collect(self, room):
                return [manager.request_status.get(room) for manager in managers]

        class RejectOnceGrammar:
            finished = False
            current_token = None

            def __init__(self):
                self.reject = True
                self.accepted = []

            def accept_token(self, token):
                self.current_token = token
                if self.reject:
                    self.reject = False
                    raise ValueError("downstream selected-read result was invalid")
                self.accepted.append(token)

            def rollback(self, count):
                assert count <= len(self.accepted)
                del self.accepted[-count:]

        fixture = TestMooncakeSelectedReadRetry()
        for relay, rejection in product((True, False), (None, "sampling mask", "grammar")):
            with self.subTest(release_relay=relay, rejection=rejection):
                network, freed, metadata = deque(), [], []
                managers, schedulers, requests = [], [], []
                decoder = decode_manager(MooncakeKVManager)
                decoder.request_status[ROOM] = KVPoll.Transferring
                decoder.prefill_response_tracker[ROOM] = set()
                decoder.required_prefill_response_num_table[ROOM] = 8
                decoder._staging_handler = None
                decoder.local_ip, decoder.rank_port = DECODE_IP, DECODE_PORT
                decoder.kv_args = object()
                decoder._send_multipart_locked = (
                    lambda address, parts, **kw: network.append((address, parts))
                )
                endpoints = {f"tcp://{DECODE_IP}:{DECODE_PORT}": decoder}

                def deliver():
                    while network:
                        address, parts = network.popleft()
                        target = endpoints[address]
                        if target.handle_atrium_retry_message(parts):
                            continue
                        if parts[0] == b"AUX_DATA":
                            target._handle_aux_data(parts)
                            continue
                        attempt = 0
                        if parts[0] == b"ATRIUM_RETRY_STATUS":
                            attempt, parts = int(parts[1]), parts[2:]
                        room, status, rank, reason = target.parse_kv_status_message(parts)
                        target.apply_prefill_status(
                            bootstrap_room=room, status=status, prefill_rank=rank,
                            failure_reason=reason, attempt=attempt,
                        )

                for stage in range(8):
                    manager = fixture._retry_manager()
                    manager.request_status = ReplicatedStatus({ROOM: KVPoll.WaitingForInput})
                    manager.pp_size, manager.pp_rank = 8, stage
                    manager.rank_port = 5000 + stage
                    manager.failure_lock = threading.Lock()
                    manager.failure_records = {}
                    manager.disaggregation_mode = DisaggregationMode.PREFILL
                    manager.kv_shard_size = 1
                    manager.enable_all_cp_ranks_for_transfer = False
                    manager.is_dummy_cp_rank = False
                    manager.transfer_timeout = 0
                    # Restore real status and conclusion methods from the worker
                    # fixture, which otherwise observes those calls with mocks.
                    for name in ("check_status", "update_status", "conclude_transfer", "conclude_failure"):
                        delattr(manager, name)
                    (info,) = manager.transfer_infos[ROOM].values()
                    manager.transfer_infos[ROOM] = {f"{DECODE_IP}:{DECODE_PORT}": info}
                    manager._send_multipart_locked = (
                        lambda address, parts, **kw: network.append((address, parts))
                    )
                    manager.send_aux = (
                        lambda info, index, ptrs, m=manager: m.send_aux_data_to_endpoint(
                            info.endpoint, info.dst_port, ROOM, 0, 7,
                            str(requests[m.pp_rank].output_ids[0]).encode(),
                        ) or 0
                    )
                    endpoints[f"tcp://10.0.0.1:{manager.rank_port}"] = manager
                    managers.append(manager)

                    req = Req("coupled", "", [1, 2, 3, 4], SamplingParams())
                    req.kv = ReqKvInfo(req_pool_idx=1, kv_allocated_len=4)
                    req.bootstrap_room = ROOM
                    req.metadata_buffer_index = 7
                    req.pending_bootstrap = False
                    req.disagg_decode_prefix_len = 0
                    req.time_stats = Mock()
                    sender = CommonKVSender.__new__(CommonKVSender)
                    sender.kv_mgr, sender.bootstrap_room = manager, ROOM
                    sender.conclude_state = None
                    sender.curr_idx, sender.num_kv_indices, sender.aux_index = 0, 1, 7
                    sender._early_send_wait_event = None
                    sender._transfer_start_time = None
                    sender._transfer_num_kv_indices = 0
                    sender.trace_ctx = Mock()
                    req.disagg_kv_sender = sender
                    scheduler = CoupledScheduler()
                    scheduler.checkpoint_disagg_prefill = Mock()
                    scheduler.waiting_queue = []
                    scheduler.processed_tokens_counter = 0
                    scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = None
                    scheduler.pp_group = SimpleNamespace(is_first_rank=stage == 0)
                    scheduler.pp_release_sync_work_list = []
                    scheduler.atrium_read_result_rejected = Mock(return_value=True)
                    scheduler.send_kv_chunk = (
                        lambda request, **kw: request.disagg_kv_sender.send(
                            np.array([1], dtype=np.int32)
                        )
                    )
                    schedulers.append(scheduler)
                    requests.append(req)

                def release_pass():
                    if relay:
                        carried = []

                        def relay_network(data, *args, **kwargs):
                            if data is not None:
                                carried[:] = [data]
                            return carried[0]

                        with patch(
                            "sglang.srt.managers.scheduler_pp_mixin.pp_sync_polls",
                            side_effect=relay_network,
                        ):
                            for scheduler in schedulers:
                                polls = scheduler._pp_pd_relay_prefill_release_polls()
                                scheduler.process_disagg_prefill_inflight_queue(
                                    pp_consensus_polls=polls
                                )
                    else:
                        carried = None
                        for scheduler in schedulers:
                            scheduler._pp_recv_pyobj_from_prev_stage = lambda: carried
                            carried = scheduler._pp_pd_get_prefill_transferred_ids()
                        for scheduler in schedulers:
                            scheduler.process_disagg_prefill_inflight_queue(carried)

                def release_pages(req, cache, *, checkpoint):
                    self.assertTrue(all(
                        (m._atrium_attempts or {}).get(ROOM) == 1
                        or m.atrium_retry_ready(ROOM, 1)
                        for m in managers
                    ))
                    freed.append(requests.index(req))
                    _free_req(req, cache, checkpoint=checkpoint)

                with (
                    patch("sglang.srt.disaggregation.utils._all_reduce_polls", side_effect=lambda polls, group: polls),
                    patch("sglang.srt.disaggregation.prefill.release_kv_cache", side_effect=release_pages),
                    patch("sglang.srt.disaggregation.mooncake.conn.AuxDataCodec.deserialize_data_to_buffer", side_effect=lambda *args: metadata.append(args[-1])),
                ):
                    # A locally valid stage may reject a sampled result before
                    # stage 5's read failure arrives. That is a consumer rejection,
                    # not a client error; it must join the same retry decision.
                    for stage, (scheduler, req) in enumerate(zip(schedulers, requests)):
                        result = _result()
                        if stage == 2 and rejection == "grammar":
                            req.grammar = RejectOnceGrammar()
                        elif stage == 2 and rejection == "sampling mask":
                            req.return_sampling_mask = True
                            req.sampling_mask_rows = Mock()
                            result.logits_output = SimpleNamespace(
                                sampling_mask_output=None,
                                next_token_sampling_mask_status=[1],
                            )
                            scheduler.batch_result_processor.get_sampling_mask_finish_reason = (
                                Mock(return_value=FINISH_ABORT("invalid sampling mask"))
                            )
                        if stage == 5:
                            scheduler.begin_atrium_read_retry(req, "counter mismatch")
                        scheduler.process_batch_result_disagg_prefill(_batch(req), result)
                        if stage == 2 and rejection is not None:
                            self.assertFalse(hasattr(requests[5], "_atrium_read_retry"))
                            self.assertEqual(req._atrium_read_retry, (1, "consumer rejection: " + rejection))
                            self.assertEqual(list(req.output_ids), [])
                            self.assertIsNone(req.to_finish)
                            req.time_stats.trace_ctx.abort.assert_not_called()
                    failed_stages = {5} if rejection is None else {2, 5}
                    for stage, manager in enumerate(managers):
                        if stage not in failed_stages:
                            fixture._run_queued(manager)
                    deliver()
                    self.assertEqual(decoder.prefill_response_tracker[ROOM], set(range(8)) - failed_stages)
                    self.assertEqual(decoder.request_status[ROOM], KVPoll.Transferring)
                    self.assertTrue(metadata)

                    release_pass()
                    self.assertEqual(freed, [])
                    for manager in managers[:-1]:
                        fixture._run_queued(manager)
                    deliver()
                    self.assertEqual(decoder.prefill_response_tracker[ROOM], set())
                    release_pass()
                    self.assertEqual(freed, [])
                    self.assertTrue(all(req.kv.holds_kv for req in requests))

                    fixture._run_queued(managers[-1])
                    deliver()
                    release_pass()  # Each stage advertises local result/read quiet.
                    self.assertEqual(freed, [])
                    release_pass()  # One all-stage decision retires every old row.
                    self.assertEqual(freed, list(range(8)))
                    self.assertTrue(all(s.waiting_queue == [r] for s, r in zip(schedulers, requests)))
                    self.assertTrue(all(r.metadata_buffer_index == 7 for r in requests))
                    self.assertTrue(all(not r.output_ids and r.finished_reason is None for r in requests))
                    self.assertTrue(all(r.cache_request_handle.attempt_id == 1 for r in requests))
                    release_pass()
                    self.assertEqual(freed, list(range(8)))
                    for scheduler in schedulers:
                        self.assertTrue(all(not call.args[0] for call in scheduler.output_streamer.stream_output.call_args_list))

                    # Native cold results resend from cursor zero into the same
                    # metadata slots. Old marks cannot supplement new rank 7.
                    for scheduler, req in zip(schedulers, requests):
                        req.kv = ReqKvInfo(req_pool_idx=2, kv_allocated_len=4)
                        result = _result()
                        if req.return_sampling_mask:
                            result.logits_output = SimpleNamespace(
                                sampling_mask_output=None,
                                next_token_sampling_mask_status=[0],
                            )
                            scheduler.batch_result_processor.get_sampling_mask_finish_reason.return_value = None
                            scheduler.batch_result_processor.add_sampling_mask_return_values = Mock()
                        if req.grammar is not None:
                            self.assertIsNone(req.grammar.current_token)
                        scheduler.process_batch_result_disagg_prefill(_batch(req), result)
                    if relay:
                        for stale_poll in (KVPoll.Retry, KVPoll.RetryReady):
                            # Remote PP status delivery lags the completed retry;
                            # the real consensus poll must not begin attempt 2.
                            with patch.object(
                                managers[0].request_status, "collect",
                                return_value=[KVPoll.Transferring] * 7 + [stale_poll],
                            ):
                                release_pass()
                            self.assertTrue(all(r._atrium_read_attempt == 1 for r in requests))
                            self.assertTrue(all(not hasattr(r, "_atrium_read_retry") for r in requests))
                            self.assertTrue(all(s.disagg_prefill_inflight_queue == [r] for s, r in zip(schedulers, requests)))
                            self.assertEqual(freed, list(range(8)))
                    fixture._run_queued(managers[7])
                    deliver()
                    for stage in range(7):
                        decoder.apply_prefill_status(
                            bootstrap_room=ROOM, status=KVPoll.Success,
                            prefill_rank=stage, attempt=0,
                        )
                    self.assertEqual(decoder.prefill_response_tracker[ROOM], {7})
                    self.assertEqual(decoder.request_status[ROOM], KVPoll.Transferring)
                    for manager in managers[:7]:
                        fixture._run_queued(manager)
                        deliver()
                    self.assertEqual(decoder.prefill_response_tracker[ROOM], set(range(8)))
                    self.assertEqual(decoder.request_status[ROOM], KVPoll.Success)
