"""Tests for deferred chunked-prefill aborts."""

import unittest
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

import threading  # noqa: E402

from sglang.srt.disaggregation import utils as disagg_utils  # noqa: E402
from sglang.srt.disaggregation.base.conn import KVPoll  # noqa: E402
from sglang.srt.disaggregation.common.conn import (  # noqa: E402
    CommonKVManager,
    CommonKVSender,
)
from sglang.srt.disaggregation.common.messages import AckTarget  # noqa: E402
from sglang.srt.managers.io_struct import AbortReq  # noqa: E402
from sglang.srt.managers.req import Req  # noqa: E402
from sglang.srt.managers.req_types import FINISH_ABORT  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components import (  # noqa: E402
    request_retirer as retirer_mod,
)
from sglang.srt.managers.scheduler_components.inflight_steps import (  # noqa: E402
    InflightSteps,
)
from sglang.srt.managers.scheduler_components.request_list import move  # noqa: E402
from sglang.test.scheduler_test_utils import (  # noqa: E402
    FakeReq,
    empty_request_lists,
    idle_sampling_params_pool,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeReq(FakeReq):
    """Minimal stand-in for Req: only the fields the abort paths touch."""

    request_finish = Req.request_finish
    clear_requested_finish = Req.clear_requested_finish
    finish_outside_step = Req.finish_outside_step

    def __init__(self, rid: str):
        self.rid = rid
        # Mirrors Req.kv; the abort paths read only these fields.
        self.kv = SimpleNamespace(
            holds_kv=True, holds_mamba=False, retraction_backup=None
        )
        self.to_finish = None
        self._finished = False
        self.discard_output_reason = None
        self.pp_linker_verdict_pending = False
        self.return_logprob = False
        self.output_ids = []
        self.weight_version_events = []
        self.prefill_weight_versions = None
        self.time_stats = Mock()
        self.cache_request_handle = None

    def finished(self):
        return self._finished


def _make_scheduler(pending_req, *, chunked_req, running_reqs) -> Scheduler:
    sched = Scheduler.__new__(Scheduler)
    sched.enable_unified_cache_external_linker = False
    empty_request_lists(sched)
    sched.enable_continuous_input_polling = False
    sched.inflight_steps = InflightSteps()
    if chunked_req is not None:
        move([chunked_req], sched.chunked_reqs)
    sched._pending_chunked_abort_req = pending_req
    sched.enable_hicache_storage = False
    sched.mm_receiver = None
    sched.rust_server = None
    sched.running_batch = SimpleNamespace(reqs=running_reqs)
    sched.last_batch = None
    sched.beam_coordinator = Mock()
    sched.output_streamer = Mock()
    sched.metrics_reporter = SimpleNamespace(enable_metrics=False)
    sched.enable_hisparse = False
    sched.tree_cache = Mock()
    sched.hisparse_coordinator = None
    sched.uocr_runtime = None
    sched.ipc_channels = Mock()
    sched.sampling_params_pool = idle_sampling_params_pool()
    sched.init_request_retirer()
    return sched


_TIMEOUT_MESSAGE = "Request running timeout reached."


def _timeout_abort(rid: str) -> AbortReq:
    """The abort `Scheduler._poll_timeout_aborts` emits for a request."""
    return AbortReq(
        rid=rid,
        abort_message=_TIMEOUT_MESSAGE,
        finished_reason={
            "type": "abort",
            "status_code": 503,
            "message": _TIMEOUT_MESSAGE,
        },
    )


class TestPendingChunkedAbortRace(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology())

    def test_req_left_chunked_slot_is_aborted(self):
        req = _FakeReq("zombie_rid")
        sched = _make_scheduler(req, chunked_req=None, running_reqs=[req])
        sched._pending_chunked_abort_reason = FINISH_ABORT(
            message=_TIMEOUT_MESSAGE, status_code=503
        )

        sched.process_pending_chunked_abort()

        self.assertIsNotNone(req.to_finish, "recorded abort was never applied")
        self.assertEqual(req.to_finish.status_code, 503)
        self.assertEqual(req.to_finish.message, _TIMEOUT_MESSAGE)
        self.assertIsNone(sched._pending_chunked_abort_req)

    def test_discarded_chunk_keeps_its_abort_reason(self):
        req = _FakeReq("failed_load")
        req.discard_output_reason = FINISH_ABORT("External KV cache load failed", 503)
        sched = _make_scheduler(req, chunked_req=req, running_reqs=[])

        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
        ):
            sched.process_pending_chunked_abort()

        self.assertEqual(req.finished_reason.status_code, 503)
        (abort_req, _), _ = sched.ipc_channels.send_to_tokenizer.send_output.call_args
        self.assertEqual(abort_req.finished_reason, req.discard_output_reason.to_json())

    def test_timeout_abort_of_chunked_req_keeps_its_reason(self):
        """REGRESSION: a timeout abort of a request in the chunked slot reaches
        the tokenizer with its 503, as it does for a waiting or a running one."""
        req = _FakeReq("long_prompt")
        sched = _make_scheduler(None, chunked_req=req, running_reqs=[])

        sched.abort_request(_timeout_abort(req.rid))
        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
        ):
            sched.process_pending_chunked_abort()

        self.assertEqual(req.finished_reason.status_code, 503)
        (abort_req, _), _ = sched.ipc_channels.send_to_tokenizer.send_output.call_args
        self.assertEqual(abort_req.finished_reason, req.finished_reason.to_json())
        self.assertEqual(abort_req.finished_reason["message"], _TIMEOUT_MESSAGE)

    def test_timeout_abort_of_a_prefix_rid_sends_no_reason(self):
        """A timeout of `job_1` also matches `job_10` by prefix; `job_10` must not
        be told it timed out."""
        req = _FakeReq("job_10")
        sched = _make_scheduler(None, chunked_req=req, running_reqs=[])

        sched.abort_request(_timeout_abort("job_1"))
        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
        ):
            sched.process_pending_chunked_abort()

        (abort_req, _), _ = sched.ipc_channels.send_to_tokenizer.send_output.call_args
        self.assertIsNone(abort_req.finished_reason)

    def test_prefix_match_keeps_the_chunked_reqs_own_timeout(self):
        """`job_10` and `job_1` time out together: `job_10` keeps its own 503
        whichever abort is handled first."""
        for order in (("job_10", "job_1"), ("job_1", "job_10")):
            with self.subTest(order=order):
                req = _FakeReq("job_10")
                sched = _make_scheduler(None, chunked_req=req, running_reqs=[])

                for rid in order:
                    sched.abort_request(_timeout_abort(rid))
                with (
                    patch.object(sched.request_retirer, "_detach"),
                    patch.object(retirer_mod, "release_kv_cache"),
                ):
                    sched.process_pending_chunked_abort()

                self.assertEqual(req.finished_reason.status_code, 503)
                (abort_req, _), _ = (
                    sched.ipc_channels.send_to_tokenizer.send_output.call_args
                )
                self.assertEqual(
                    abort_req.finished_reason, req.finished_reason.to_json()
                )


class _SendBookkeeping(CommonKVManager):
    """A connection's room status and send bookkeeping, without sockets."""

    def __init__(self):
        self.request_status = {}
        self.deferred_bootstrap = None
        self._deferred_ack_targets = {}
        self._deferred_ack_poisoned_rooms = set()
        self._staging_outstanding = {}
        self.failure_lock = threading.Lock()
        self.failure_records = {}
        self.req_to_decode_prefix_len = {}
        self.transfer_infos = {}
        self._staging_ctx = None


class TestPrefillAbortRetiresSendRecord(CustomTestCase):
    """REGRESSION: abort paths that never clear the sender still drop the
    room's send record after its first chunk was sent. The request is parked
    in the transfer queue until that chunk ends, then released and streamed
    once; the drained ACK fires once, from the transfer worker."""

    ROOM = 42

    def setUp(self):
        enter_scope(self, published_topology(disaggregation_mode="prefill"))
        # Single rank: the TP/CP reduction is the identity.
        enter_scope(
            self,
            patch.object(disagg_utils, "_all_reduce_polls", lambda polls, group: polls),
        )

    def _sender_after_first_chunk(self):
        manager = _SendBookkeeping()
        manager.update_status(self.ROOM, KVPoll.Bootstrapping)
        manager.update_status(self.ROOM, KVPoll.Transferring)
        manager.send_kv_status_message = Mock()
        manager._send_abort_ack = Mock()
        sender = CommonKVSender.__new__(CommonKVSender)
        sender.kv_mgr = manager
        sender.bootstrap_room = self.ROOM
        sender.conclude_state = None
        sender._owns_bootstrap_room = True
        sender.trace_ctx = Mock()
        # The first chunk, queued for the transfer worker and finished by it.
        record = manager.send_record(self.ROOM)
        manager.note_send_enqueued(self.ROOM)
        manager.note_send_finished(self.ROOM, record)
        self.assertEqual(manager.send_counts(self.ROOM), (1, 1))
        # Decode aborted too and waits for this rank's drain acknowledgement,
        # owed once a chunk still in flight drains: the abort leaves it owed.
        manager._staging_outstanding[self.ROOM] = 1
        manager.register_deferred_ack_target(
            self.ROOM, AckTarget("10.0.0.2", 7000, generation=1)
        )
        return manager, sender

    def _req(self, rid, sender):
        req = _FakeReq(rid)
        req.disagg_kv_sender = sender
        req.bootstrap_room = self.ROOM
        req.metadata_buffer_index = -1
        req.pending_bootstrap = False
        req.cache_request_handle = Mock()
        req.finished_reason = None
        return req

    def _scheduler(self, pending_req, *, chunked_req):
        sched = _make_scheduler(pending_req, chunked_req=chunked_req, running_reqs=[])
        sched.req_to_metadata_buffer_idx_allocator = Mock()
        sched.attn_cp_cpu_group = sched.attn_tp_cpu_group = object()
        sched.scheduler_stage_metrics = None
        sched._release_mm_inputs = Mock()
        return sched

    def _assert_parked(self, manager, sender):
        # The abort concluded the room failed and retired its sends; the room
        # stays failed, and the drain acknowledgement owed, while a chunk is
        # still in flight.
        self.assertEqual(manager._send_records, {})
        self.assertEqual(sender.conclude_state, KVPoll.Failed)
        self.assertEqual(manager.request_status[self.ROOM], KVPoll.Failed)
        self.assertIn(self.ROOM, manager._deferred_ack_targets)
        manager._send_abort_ack.assert_not_called()

    def _release_after_the_chunk(self, sched, manager, req):
        """Poll the transfer queue while the chunk is in flight, then after the
        transfer worker ended it; return what the queue streamed."""
        self.assertEqual(sched.process_disagg_prefill_transfer_queue(), [])
        self.assertEqual(list(sched.disagg_prefill_transfer_queue), [req])
        # What the transfer worker does when the chunk ends.
        manager._add_staging_outstanding(self.ROOM, -1)
        manager._maybe_ack_drained_abort(self.ROOM)
        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache") as release_kv_cache,
        ):
            self.assertEqual(sched.process_disagg_prefill_transfer_queue(), [req])
        release_kv_cache.assert_called_once_with(req, ANY, checkpoint=False)
        self.assertNotIn(self.ROOM, manager.request_status)
        manager._send_abort_ack.assert_called_once()
        calls = sched.output_streamer.stream_output.call_args_list
        return [r for call in calls for r in call.args[0]]

    def test_aborted_prefill_result(self):
        manager, sender = self._sender_after_first_chunk()
        req = self._req("aborted-result", sender)
        sched = self._scheduler(None, chunked_req=None)

        self.assertFalse(sched._retire_aborted_prefill_result(req))

        self.assertEqual(list(sched.disagg_prefill_transfer_queue), [req])
        self._assert_parked(manager, sender)
        self.assertEqual(self._release_after_the_chunk(sched, manager, req), [req])

    def test_chunked_prefill_abort_with_a_chunk_in_flight(self):
        manager, sender = self._sender_after_first_chunk()
        req = self._req("aborted-chunk", sender)
        sched = self._scheduler(req, chunked_req=req)

        sched.process_pending_chunked_abort()

        self.assertIsNone(sched.chunked_req)
        self.assertIsNone(sched._pending_chunked_abort_req)
        self.assertEqual(list(sched.disagg_prefill_transfer_queue), [req])
        self._assert_parked(manager, sender)
        # The queue streams the abort once; no abort echo goes to the tokenizer.
        self.assertEqual(self._release_after_the_chunk(sched, manager, req), [req])
        sched.ipc_channels.send_to_tokenizer.send_output.assert_not_called()
        self.assertEqual(req.finished_reason.message, "Aborted")
        # The chunk launched before the abort lands after it: nothing to retire.
        self.assertFalse(sched._retire_aborted_prefill_result(req))


if __name__ == "__main__":
    unittest.main(verbosity=2)
