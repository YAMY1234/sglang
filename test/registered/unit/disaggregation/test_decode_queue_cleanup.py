import random
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import KVTransferError
from sglang.srt.disaggregation.decode import (
    _EAGER_RELEASE,
    LAND_DONE,
    LAND_FAILED,
    LAND_PENDING,
    DecodePreallocQueue,
    DecodeRequest,
    DecodeTransferQueue,
    HitPrefixLanding,
    HitPrefixLandings,
    _PendingPublish,
    hit_prefix_landing_enabled,
)
from sglang.srt.disaggregation.decode_hicache_mixin import (
    HiCacheRestoreGatedKVReceiver,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.utils import ReqToMetadataIdxAllocator
from sglang.srt.environ import envs
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, decode_queue, leaving_retirer
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")


def _run_as_single_rank(test: unittest.TestCase) -> None:
    # The transfer queue sizes its release collectives from the gloo group;
    # these tests have no process group, so answer as one rank.
    world_size = patch("torch.distributed.get_world_size", return_value=1)
    world_size.start()
    test.addCleanup(world_size.stop)


class TestDecodeQueueCleanup(CustomTestCase):
    def setUp(self):
        _run_as_single_rank(self)
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_a_request_stops_waiting_when_prefill_info_never_arrives(self):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._max_ensure_retries = 1
        queue._ensure_retry_interval = 0
        queue._ensure_retry_count = {"127.0.0.1:11500": 0}
        queue._ensure_last_attempt_time = {}
        queue.kv_manager = MagicMock()
        queue.kv_manager.try_ensure_parallel_info.return_value = False

        waiting = SimpleNamespace(
            req=SimpleNamespace(rid="waiting"),
            kv_receiver=MagicMock(),
            awaiting_prefill_dp_rank=True,
        )

        ready = queue._ensure_prefill_info({"127.0.0.1:11500": [waiting]})

        self.assertEqual(ready, {})
        waiting.kv_receiver.abort.assert_called_once()
        self.assertFalse(waiting.awaiting_prefill_dp_rank)


class TestHeldDestinationPublication(CustomTestCase):
    def setUp(self):
        super().setUp()
        _run_as_single_rank(self)
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def make_queue(self):
        queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
        queue.gloo_group = object()
        receiver = SimpleNamespace(
            poll=MagicMock(return_value=KVPoll.WaitingForInput),
            send_metadata=MagicMock(),
        )
        event = SimpleNamespace(query=MagicMock(return_value=True))
        entry = SimpleNamespace(
            req=FakeReq(),
            kv_receiver=receiver,
            pending_metadata=(event, ("pages", 3, None), {}),
            pending_receive=None,
            is_rebootstrap=False,
        )
        queue.queue = decode_queue(ListKind.PD_RECEIVING, [entry])
        return queue, entry, event, receiver

    def test_failed_receiver_keeps_destination_unpublished(self):
        queue, entry, _, receiver = self.make_queue()
        receiver.poll.return_value = KVPoll.Failed
        queue.publish_pending_metadata()
        receiver.send_metadata.assert_not_called()
        self.assertIsNotNone(entry.pending_metadata)


class _GateReceiver:
    def __init__(self, poll):
        self._poll = poll
        self.require_staging = False

    def poll(self):
        return self._poll

    def clear(self):
        pass

    def failure_exception(self):
        raise KVTransferError(
            7, "Failed due to an unknown reason from another rank", True
        )


def _gated_decode_req(poll, restore_status):
    return SimpleNamespace(
        req=FakeReq(rid="r", bootstrap_room=7, return_logprob=False),
        kv_receiver=_GateReceiver(poll),
        metadata_buffer_index=3,
        hicache_restore_status=restore_status,
        pending_metadata=None,
        pending_receive=None,
    )


class TestDecodeHiCacheRestoreGate(CustomTestCase):
    def setUp(self):
        super().setUp()
        _run_as_single_rank(self)

    def test_gate_folds_restore_outcome_into_terminal_poll_only(self):
        cases = [
            (KVPoll.Success, HiCacheRestoreResult.READY, KVPoll.Success),
            (KVPoll.Success, HiCacheRestoreResult.PENDING, KVPoll.Transferring),
            (KVPoll.Success, HiCacheRestoreResult.FAILED, KVPoll.Failed),
            (KVPoll.Transferring, HiCacheRestoreResult.FAILED, KVPoll.Transferring),
            (
                KVPoll.WaitingForInput,
                HiCacheRestoreResult.FAILED,
                KVPoll.WaitingForInput,
            ),
            (KVPoll.Failed, HiCacheRestoreResult.PENDING, KVPoll.Failed),
        ]
        for poll, status, expected in cases:
            with self.subTest(poll=poll, status=status):
                gated = HiCacheRestoreGatedKVReceiver(_gated_decode_req(poll, status))
                self.assertEqual(gated.poll(), expected)

    @patch("sglang.srt.disaggregation.decode.prepare_abort")
    def test_move_transferred_branches_on_reduced_poll_only(self, mock_prepare_abort):
        def make_queue(decode_req, peer_poll):
            queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
            queue.queue = decode_queue(ListKind.PD_RECEIVING, [decode_req])
            queue.enable_staging = False
            queue.enable_host_receive = False
            queue.enable_deferred_kv_release = False
            queue.gloo_group = MagicMock()
            queue.req_to_metadata_buffer_idx_allocator = MagicMock()
            queue.tp_rank = 0
            queue.tree_cache = MagicMock()
            queue.metadata_buffers = SimpleNamespace(bootstrap_room=[None] * 4)
            queue.metadata_buffers.clear_slot = lambda idx: (
                queue.metadata_buffers.bootstrap_room.__setitem__(idx, 0)
            )
            queue._clean_hicache_prefetch_resources = MagicMock()
            queue._commit_transfer_to_req = MagicMock()
            queue._record_transfer_failure = MagicMock()
            scheduler = MagicMock(request_retirer=leaving_retirer())
            scheduler.enable_decode_hicache = True
            scheduler.enable_hisparse = False
            scheduler.metrics_reporter.enable_metrics = False
            queue.scheduler = scheduler

            def reduce_with_peer(
                pollers, group, decode_reqs=None, metadata_buffers=None
            ):
                return [min(int(p.poll()), int(peer_poll)) for p in pollers]

            patcher = patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                side_effect=reduce_with_peer,
            )
            patcher.start()
            self.addCleanup(patcher.stop)
            return queue

        decode_req = _gated_decode_req(KVPoll.Success, HiCacheRestoreResult.FAILED)
        queue = make_queue(decode_req, peer_poll=KVPoll.Failed)
        self.assertEqual(queue.move_transferred(IndexedReqList(ListKind.WAITING)), [])
        self.assertEqual(list(queue.queue.items()), [])
        queue._commit_transfer_to_req.assert_not_called()
        queue._record_transfer_failure.assert_called_once_with("HiCache restore failed")
        mock_prepare_abort.assert_called_once()

        mock_prepare_abort.reset_mock()
        decode_req = _gated_decode_req(KVPoll.Success, HiCacheRestoreResult.READY)
        queue = make_queue(decode_req, peer_poll=KVPoll.Failed)
        self.assertEqual(queue.move_transferred(IndexedReqList(ListKind.WAITING)), [])
        queue._commit_transfer_to_req.assert_not_called()
        queue._record_transfer_failure.assert_called_once_with(
            "Failed due to an unknown reason from another rank"
        )
        mock_prepare_abort.assert_called_once()

        mock_prepare_abort.reset_mock()
        decode_req = _gated_decode_req(KVPoll.Transferring, HiCacheRestoreResult.FAILED)
        queue = make_queue(decode_req, peer_poll=KVPoll.Success)
        self.assertEqual(queue.move_transferred(IndexedReqList(ListKind.WAITING)), [])
        self.assertEqual(list(queue.queue.items()), [decode_req])
        mock_prepare_abort.assert_not_called()
        queue.scheduler.request_retirer.release.assert_not_called()


class _PollingReceiver:
    def __init__(self, poll=KVPoll.WaitingForInput):
        self.clear_called = False
        self.conclude_state = None
        self._poll = poll
        self.send_metadata = MagicMock()

    def poll(self):
        return self._poll

    def clear(self):
        self.clear_called = True

    def failure_exception(self):
        return None


def _local_reduce(flags, group, op):
    return flags


class _HoldingStorage:
    """The storage surface a deferred publish uses: the move count, the
    receive-row hold, and network-transfer recording (none: no rows move)."""

    owner = "full"

    def __init__(self, epochs=(0,)):
        self._epochs = iter(epochs)
        self._epoch = 0
        self.holds = {}
        self.ended = []
        self.recorded = []

    def move_epoch(self):
        self._epoch = next(self._epochs, self._epoch)
        return self._epoch

    def hold_receive_rows(self, req, *, token_start, token_end, signal):
        self.holds[req.rid] = (token_start, token_end, signal)

    def end_receive_hold(self, req):
        self.holds.pop(req.rid, None)
        self.ended.append(req.rid)

    def wire_entries(self):
        return ()

    def record_network_transfer(self, req, *, pages, page_size, states, writes, peer):
        self.recorded.append((req.rid, self.owner, list(np.asarray(pages))))


class TestDeferredDestinationPublish(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        for target in ("stream", "current_stream", "Event"):
            patcher = patch(f"sglang.srt.disaggregation.decode.torch.cuda.{target}")
            patcher.start()
            self.addCleanup(patcher.stop)
        self.storage = _HoldingStorage()
        patcher = patch(
            "sglang.srt.disaggregation.decode.kv_storage_of",
            side_effect=lambda *_: self.storage,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _deferring_queue(self, decode_reqs):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.pp_size = 1
        queue.gloo_group = object()
        queue.queue = decode_queue(ListKind.PD_PREALLOC, decode_reqs)
        queue.retracted_queue = []
        queue.num_reserved_decode_tokens = 0
        queue._num_published_destinations = 0
        queue._defer_publish = True
        queue._pending_publish = []
        queue._publish_stream = MagicMock()
        queue._resolve_pending_reqs = MagicMock()
        queue._update_handshake_waiters = MagicMock()
        queue._uses_swa_tail_prealloc = MagicMock(return_value=False)
        queue._uses_swa_reservation = MagicMock(return_value=False)
        queue._allocatable_token_budgets = MagicMock(return_value=1000)
        queue._prealloc_reservation_fits = MagicMock(return_value=True)
        queue.req_to_token_pool = MagicMock()
        queue.req_to_token_pool.available_size.return_value = 4
        queue.req_to_token_pool.holds_state_slots = False
        queue.req_to_token_pool.req_to_token = torch.arange(32).reshape(4, 8)

        def pre_alloc(req, *args):
            req.kv.req_pool_idx = 1
            return queue.req_to_token_pool.req_to_token[1, : len(req.origin_input_ids)]

        queue._pre_alloc = MagicMock(side_effect=pre_alloc)
        queue.draft_kv_ring = None
        queue.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(4)
        queue.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=1,
            state=None,
            translate_kv_indices_for_transfer=lambda indices: indices,
            window_pool_names=lambda: (),
            request_allocators={},
        )
        queue.kv_manager = SimpleNamespace(
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[])
        )
        queue.transfer_queue = SimpleNamespace(
            queue=decode_queue(ListKind.PD_RECEIVING),
            enable_staging=False,
            enable_deferred_kv_release=False,
        )
        queue.tree_cache = MagicMock()
        queue.scheduler = MagicMock(
            enable_priority_scheduling=False,
            enable_hisparse=False,
            enable_lora=False,
            enable_decode_hicache=False,
        )
        queue.scheduler.running_batch.reqs = []
        return queue

    @staticmethod
    def _decode_req(receiver):
        req = FakeReq(
            rid="deferred",
            origin_input_ids=[1] * 5,
            output_ids=[],
            kv=ReqKvInfo(),
            finished_reason=None,
            sampling_params=SimpleNamespace(max_new_tokens=4),
            time_stats=MagicMock(),
        )
        return DecodeRequest(req=req, kv_receiver=receiver, waiting_for_input=True)

    @staticmethod
    def _pending(decode_req):
        decode_req.awaiting_publish = True
        return _PendingPublish(
            allocated=MagicMock(),
            decode_req=decode_req,
            dst_kv_indices=torch.arange(4),
            prefix_len=0,
            total_prefix_len=0,
            fill_len=4,
        )

    def test_deferred_destination_keeps_its_metadata_slot_until_published(self):
        # The transfer queue frees the metadata slot of any request it fails, so
        # a deferred request must own one before joining the queue, and the
        # publish must send that slot instead of taking a second one.
        receiver = _PollingReceiver()
        decode_req = self._decode_req(receiver)
        queue = self._deferring_queue([decode_req])

        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue), ([decode_req], [])
        )

        receiver.send_metadata.assert_not_called()
        self.assertTrue(decode_req.awaiting_publish)
        self.assertEqual(decode_req.metadata_buffer_index, 0)
        self.assertEqual(queue.req_to_metadata_buffer_idx_allocator.available_size(), 3)
        entry_time = decode_req.req.time_stats.set_decode_transfer_queue_entry_time
        entry_time.assert_called_once()

        allocated = queue._pending_publish[0].allocated
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            queue.publish_pending_destinations()

        queue._publish_stream.wait_event.assert_called_once_with(allocated)
        receiver.send_metadata.assert_called_once()
        entry_time.assert_called_once()
        page_indices, metadata_index, state_indices = (
            receiver.send_metadata.call_args.args
        )
        self.assertEqual(page_indices.tolist(), [8, 9, 10, 11, 12])
        self.assertEqual(metadata_index, 0)
        self.assertEqual(queue.req_to_metadata_buffer_idx_allocator.available_size(), 3)
        self.assertFalse(decode_req.awaiting_publish)
        self.assertEqual(queue._pending_publish, [])
        self.assertFalse(queue.has_published_destinations)

    def test_a_freed_prefix_lands_and_the_window_tail_comes_whole(self):
        """Prefill freed the first 3 tokens' pages: it sends the pages after
        them, the lander gets the pages of the 3, and both window entries (the
        target's and the draft's) ask for the whole window tail."""
        receiver = _PollingReceiver()
        receiver.released_prefix_len = 3
        decode_req = self._decode_req(receiver)
        queue = self._deferring_queue([decode_req])
        queue.hit_prefix = HitPrefixLandings()
        queue.kv_manager.kv_args = SimpleNamespace(
            state_types=[StateType.SWA, StateType.SWA],
            state_sub_pools=[None, "dflash_draft_window"],
        )
        queue.token_to_kv_pool_allocator.target_window_pool = lambda: None
        starts = {}

        def resume_units(sub_pool, req, *, token_start, token_boundary):
            starts[sub_pool] = token_start
            return SimpleNamespace(unit_ids=torch.arange(token_start, token_boundary))

        self.storage.resume_units = resume_units
        queue.move_preallocated(queue.transfer_queue.queue)
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            queue.publish_pending_destinations()

        page_indices, _, state_indices = receiver.send_metadata.call_args.args
        self.assertEqual(page_indices.tolist(), [11, 12])
        self.assertEqual(
            receiver.send_metadata.call_args.kwargs["decode_prefix_len"], 3
        )
        self.assertEqual(decode_req.req.disagg_decode_prefix_len, 3)
        self.assertEqual(decode_req.hit_prefix.page_ids.tolist(), [8, 9, 10])
        self.assertEqual(decode_req.hit_prefix.page_ids.dtype, np.int64)
        self.assertEqual(sorted(starts.values()), [0, 0])
        self.assertEqual([len(units) for units in state_indices], [5, 5])

    def test_deferred_publish_waits_for_a_page_move_since_its_allocation(self):
        """A page move between the allocation and the deferred publish rebinds
        the destination ids on the schedule stream, so the publish reads them
        back after that stream instead of after the allocation alone."""
        receiver = _PollingReceiver()
        decode_req = self._decode_req(receiver)
        queue = self._deferring_queue([decode_req])
        # A relief that could not keep the held rows moved pages in between.
        self.storage = _HoldingStorage(epochs=(0, 1))
        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue), ([decode_req], [])
        )
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            queue.publish_pending_destinations()

        queue._publish_stream.wait_event.assert_not_called()
        queue._publish_stream.wait_stream.assert_called_once()
        receiver.send_metadata.assert_called_once()
        self.assertEqual(self.storage.ended, ["deferred"])

    def test_inline_publish_holds_the_send_until_the_forward_is_done(self):
        """Where the deferred publish is off (staging, HiSparse, no WAR
        barrier), overlap still reuses pages the in-flight forward may write, so
        the inline publish records an event on the forward stream and holds the
        send for the transfer queue."""
        receiver = _PollingReceiver()
        decode_req = self._decode_req(receiver)
        queue = self._deferring_queue([decode_req])
        queue._defer_publish = False
        recorded = []
        ready = SimpleNamespace(record=lambda stream: recorded.append(stream))
        queue.scheduler.device_module = SimpleNamespace(Event=lambda: ready)
        queue.scheduler.forward_stream = object()

        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue), ([decode_req], [])
        )

        receiver.send_metadata.assert_not_called()
        self.assertEqual(recorded, [queue.scheduler.forward_stream])
        self.assertFalse(decode_req.awaiting_publish)
        event, args, kwargs = decode_req.pending_metadata
        self.assertIs(event, ready)
        self.assertEqual(args[0].tolist(), [8, 9, 10, 11, 12])
        self.assertEqual(args[1], decode_req.metadata_buffer_index)
        self.assertEqual(kwargs, {"decode_prefix_len": 0})
        self.assertEqual(decode_req.metadata_buffer_index, 0)

    def test_staging_readback_preserves_payload_and_waits_for_both_events(self):
        payloads = []
        original_empty, original_copy = torch.empty, torch.Tensor.copy_
        for master, staging in ((False, True), (True, False), (True, True)):
            receiver = _PollingReceiver()
            receiver.require_staging = True
            entry = self._decode_req(receiver)
            entry.req.bootstrap_room, entry.req.bootstrap_host = 17, "127.0.0.1"
            queue = self._deferring_queue([entry])
            queue._defer_publish = False
            forward_done, readback_done = MagicMock(), MagicMock()
            forward_done.query.return_value = readback_done.query.return_value = False
            queue.scheduler.device_module = SimpleNamespace(Event=lambda: forward_done)
            queue.scheduler.forward_stream = object()
            queue.transfer_queue.enable_staging = staging
            queue.transfer_queue.staging_handler = MagicMock()
            queue.token_to_kv_pool_allocator.page_size = 2
            queue.token_to_kv_pool_allocator.state_ids = lambda _: SimpleNamespace(
                ids=lambda x: x + 100
            )
            queue.req_to_token_pool.req_index_to_mamba_index_mapping = torch.arange(
                4
            ).reshape(4, 1)
            queue.kv_manager.kv_args.state_types = [StateType.MAMBA]
            queue.kv_manager.kv_args.state_sub_pools = [None]
            # A held send re-reads its rows' ids at publish.
            queue.scheduler.disagg_decode_prealloc_queue = queue

            def pinned_empty(shape, *, dtype, pin_memory):
                return original_empty(shape, dtype=dtype)

            def copy(host, device, *, non_blocking):
                self.assertTrue(non_blocking)
                return original_copy(host, device)

            with (
                envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(master),
                patch(
                    "sglang.srt.disaggregation.decode.torch.cuda.is_available",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.disaggregation.decode.torch.cuda.Event",
                    return_value=readback_done,
                ),
                patch(
                    "sglang.srt.disaggregation.decode.torch.empty",
                    side_effect=pinned_empty,
                ),
                patch.object(torch.Tensor, "copy_", copy),
            ):
                queue.move_preallocated(queue.transfer_queue.queue)
            transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
            transfer.queue = queue.transfer_queue.queue
            transfer.gloo_group = object()
            transfer.scheduler = queue.scheduler
            with patch(
                "sglang.srt.disaggregation.decode.all_reduce_flags",
                side_effect=_local_reduce,
            ):
                transfer.publish_pending_metadata()
                receiver.send_metadata.assert_not_called()
                forward_done.query.return_value = True
                transfer.publish_pending_metadata()
                self.assertEqual(
                    receiver.send_metadata.call_count, int(not (master and staging))
                )
                readback_done.query.return_value = True
                transfer.publish_pending_metadata()
            receiver.send_metadata.assert_called_once()
            pages, slot, states = receiver.send_metadata.call_args.args
            payloads.append(
                (
                    pages.tolist(),
                    slot,
                    [[x.tolist() for x in part] for part in states],
                    receiver.send_metadata.call_args.kwargs,
                )
            )
            self.assertIsNone(entry.pending_metadata)
        self.assertEqual(payloads[0], payloads[1])
        self.assertEqual(payloads[1], payloads[2])
        self.assertEqual(
            payloads[1], ([4, 5, 6], 0, [[[101]]], {"decode_prefix_len": 0})
        )

    def test_inline_publish_holds_its_rows_until_the_send(self):
        """REGRESSION: the inline publish holds its rows, not records them as
        the peer's, until the send, which re-reads their ids after a page move."""
        receiver = _PollingReceiver()
        decode_req = self._decode_req(receiver)
        queue = self._deferring_queue([decode_req])
        queue._defer_publish = False
        ready = MagicMock()
        ready.query.return_value = True
        queue.scheduler.device_module = SimpleNamespace(Event=lambda: ready)
        queue.scheduler.disagg_decode_prealloc_queue = queue
        # A page moves between the hold and the send.
        self.storage = _HoldingStorage(epochs=(0, 1))

        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue), ([decode_req], [])
        )
        self.assertIn(decode_req.req.rid, self.storage.holds)
        self.assertEqual(self.storage.recorded, [])
        receiver.send_metadata.assert_not_called()

        moved = queue.token_to_kv_pool_allocator
        moved.translate_kv_indices_for_transfer = lambda indices: indices + 100
        transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
        transfer.queue = queue.transfer_queue.queue
        transfer.gloo_group = object()
        transfer.scheduler = queue.scheduler
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            transfer.publish_pending_metadata()

        receiver.send_metadata.assert_called_once()
        page_indices = receiver.send_metadata.call_args.args[0]
        self.assertEqual(page_indices.tolist(), [108, 109, 110, 111, 112])
        self.assertEqual(
            self.storage.recorded,
            [(decode_req.req.rid, "full", [108, 109, 110, 111, 112])],
        )
        self.assertEqual(self.storage.ended, [decode_req.req.rid])
        self.assertIsNone(decode_req.pending_receive)

    def test_recompute_waits_for_held_metadata_to_be_sent(self):
        receiver = _PollingReceiver()
        decode_req = self._decode_req(receiver)
        decode_req.is_rebootstrap = True
        queue = self._deferring_queue([decode_req])
        queue._defer_publish = False
        ready = MagicMock()
        ready.query.return_value = False
        queue.scheduler.device_module = SimpleNamespace(Event=lambda: ready)
        queue.scheduler.disagg_decode_prealloc_queue = queue
        queue._submit_prefill_recompute = MagicMock(
            side_effect=lambda _: receiver.send_metadata.assert_called_once()
        )

        queue.move_preallocated(queue.transfer_queue.queue)
        queue._submit_prefill_recompute.assert_not_called()
        transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
        transfer.queue = queue.transfer_queue.queue
        transfer.gloo_group = object()
        transfer.scheduler = queue.scheduler
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            transfer.publish_pending_metadata()
            queue._submit_prefill_recompute.assert_not_called()
            ready.query.return_value = True
            transfer.publish_pending_metadata()
        queue._submit_prefill_recompute.assert_called_once_with(decode_req)

    def test_deferred_destination_holds_its_rows_until_published(self):
        """A later allocation in the same pop must not move a deferred
        request's rows before its publish reads their ids back. Unified memory
        keeps no pool-wide move gate: the deferral holds the request's receive
        rows in place, which a relief keeps whenever it can, until the publish
        has recorded the rows' transfer."""
        queue = self._deferring_queue([self._decode_req(_PollingReceiver())])

        queue.move_preallocated(queue.transfer_queue.queue)

        start, end, signal = self.storage.holds["deferred"]
        self.assertEqual((start, end), (0, 5))
        self.assertIs(signal, queue._pending_publish[0].allocated)
        self.assertFalse(queue.has_published_destinations)
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            queue.publish_pending_destinations()
        self.assertEqual(self.storage.holds, {})
        self.assertEqual(self.storage.ended, ["deferred"])

    def test_released_receiver_keeps_the_publish_reduction_aligned(self):
        """A pending request the transfer queue released keeps its slot in the
        all-reduced polls, polls as failed and is not published."""
        released = self._decode_req(None)
        live = self._decode_req(_PollingReceiver())
        queue = self._deferring_queue([])
        queue._pending_publish = [self._pending(released), self._pending(live)]
        queue._publish_destination = MagicMock()

        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ) as reduce:
            queue.publish_pending_destinations()

        self.assertEqual(
            reduce.call_args.kwargs["flags"],
            [int(KVPoll.Failed), int(KVPoll.WaitingForInput)],
        )
        queue._publish_destination.assert_called_once()
        self.assertIs(queue._publish_destination.call_args.kwargs["decode_req"], live)
        self.assertTrue(released.awaiting_publish)
        self.assertFalse(live.awaiting_publish)
        # Both holds end: the released one unpublished, the live one published.
        self.assertEqual(self.storage.ended, ["deferred", "deferred"])


class TestPublishedDestinationHandoff(CustomTestCase):
    def test_transfer_queue_takes_host_destinations_over(self):
        """REGRESSION: the transfer queue takes published host destinations
        over, so the host backing's peer-write gate reopens once they drain."""
        prealloc = DecodePreallocQueue.__new__(DecodePreallocQueue)
        prealloc._num_published_destinations = 0
        transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
        decode_req = SimpleNamespace(req=FakeReq(rid="r"), host_staged=True)
        transfer.queue = decode_queue(ListKind.PD_RECEIVING, [decode_req])
        transfer._deferred_releases = IndexedReqList(
            ListKind.PD_RELEASING, req_of=lambda entry: entry[0].req
        )
        prealloc.transfer_queue = transfer
        self.assertFalse(prealloc._host_destinations_quiescent())

        # The receive completes and the request moves on to waiting.
        move([decode_req.req], IndexedReqList(ListKind.WAITING))
        self.assertTrue(prealloc._host_destinations_quiescent())


class TestPreallocRequired(CustomTestCase):
    def _queue(self):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.token_to_kv_pool_allocator = SimpleNamespace(page_size=4)
        queue.num_reserved_decode_tokens = 8
        queue._window_tails = lambda fill_len: {"window_16": min(fill_len, 16)}
        return queue

    def test_owner_fill_and_window_tails_in_whole_pages(self):
        """BUG REGRESSION. A PD decode preallocation sizes the owner's fill and
        each window's tail in whole pages, plus the decode reservation."""
        from sglang.srt.runtime_context import get_context

        # Ten prompt tokens and three outputs: the last output is the pending
        # decode input, so twelve tokens of KV are filled.
        req = SimpleNamespace(origin_input_ids=[0] * 10, output_ids=[1, 2, 3])
        for disable_radix_cache, window_reserved in ((False, 8), (True, 0)):
            with self.subTest(disable_radix_cache=disable_radix_cache):
                override = get_context().override_server_args(
                    disable_radix_cache=disable_radix_cache
                )
                override.install()
                try:
                    full, windows = self._queue()._prealloc_required(req)
                finally:
                    override.restore()
                self.assertEqual(full, 12 + 8)
                self.assertEqual(windows, {"window_16": 12 + window_reserved})


class _Lander:
    """A lander whose poll outcome and cancel answer the test sets."""

    def __init__(self, rank=0, log=None):
        self.rank = rank
        self.log = [] if log is None else log
        self.outcome = LAND_PENDING
        self.cancel_ok = True
        self.started = []

    def start(self, req, k_tokens, page_ids):
        self.started.append((req.rid, k_tokens, list(page_ids)))

    def poll(self, rid):
        return self.outcome

    def cancel(self, rid):
        self.log.append(("cancel", self.rank, self.cancel_ok))
        return self.cancel_ok


class _LandingReceiver(_GateReceiver):
    def abort(self):
        self._poll = KVPoll.Failed


class _ScriptedLander(_Lander):
    """Its reads end at pass ``done_at`` with ``final``; a cancel drains them
    ``drain`` passes after it is first asked. Like the Atrium lander, it
    forgets a landing once it answered and then answers FAILED."""

    def __init__(self, rank, log, clock, rng):
        super().__init__(rank, log)
        self.clock = clock
        self.done_at = rng.randrange(1, 8)
        self.final = LAND_FAILED if rng.random() < 0.2 else LAND_DONE
        self.drain = rng.randrange(0, 4)
        self.asked_at = None
        self.drained = False
        self.answered = False
        self.polled_after_answer = False

    def writing(self):
        return bool(self.started) and self.clock[0] < self.done_at and not self.drained

    def poll(self, rid):
        if self.answered:
            self.polled_after_answer = True
            return LAND_FAILED
        if self.clock[0] < self.done_at:
            return LAND_PENDING
        self.answered = True
        return self.final

    def cancel(self, rid):
        if self.writing():
            if self.asked_at is None:
                self.asked_at = self.clock[0]
            self.drained = self.clock[0] >= self.asked_at + self.drain
        self.log.append(("cancel", self.rank, not self.writing()))
        return not self.writing()


class _ScriptedReceiver(_LandingReceiver):
    """Done at pass ``success_at``, or failed from pass ``fail_at`` if that
    comes first."""

    def __init__(self, clock, success_at, fail_at=None):
        super().__init__(KVPoll.Transferring)
        self.clock, self.success_at, self.fail_at = clock, success_at, fail_at

    def poll(self):
        if self.fail_at is not None and self.fail_at <= min(
            self.clock[0], self.success_at - 1
        ):
            return KVPoll.Failed
        if self.clock[0] >= self.success_at:
            return KVPoll.Success
        return KVPoll.Transferring


class _Collective:
    """An in-process attention-TP group: each member reduces in its own thread
    and every member gets the MIN/MAX of all, as gloo gives."""

    def __init__(self, size):
        self._barrier = threading.Barrier(size, timeout=10)
        self._slots = [None] * size

    def reduce(self, rank, flags, op):
        self._slots[rank] = list(flags)
        self._barrier.wait()
        pick = min if op == torch.distributed.ReduceOp.MIN else max
        reduced = [pick(column) for column in zip(*self._slots)]
        self._barrier.wait()
        return reduced


def _group_all_reduce_flags(flags, group, op):
    if not flags:
        return flags
    collective, rank = group
    return collective.reduce(rank, flags, op)


def _group_poll_and_all_reduce(pollers, group, decode_reqs=None, metadata_buffers=None):
    return _group_all_reduce_flags(
        [int(p.poll()) for p in pollers], group, torch.distributed.ReduceOp.MIN
    )


class TestHitPrefixLanding(CustomTestCase):
    """Decode lands the hit prefix prefill freed; D is several attention-TP
    members in lockstep, each its own lander, its own receiver and its own
    view of the request."""

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        for target, kwargs in (
            ("all_reduce_flags", {"side_effect": _group_all_reduce_flags}),
            ("prepare_abort", {}),
            ("end_network_transfer", {}),
            ("kv_storage_of", {}),
        ):
            patcher = patch(f"sglang.srt.disaggregation.decode.{target}", **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.log = []

    def _members(self, size=4, k_tokens=256, rids=("r",)):
        collective = _Collective(size)
        members = []
        for rank in range(size):
            lander = _Lander(rank, self.log)
            decode_reqs = []
            for n, rid in enumerate(rids):
                req = FakeReq(
                    rid=rid,
                    bootstrap_room=7 + n,
                    return_logprob=False,
                    finished_reason=None,
                )
                decode_req = DecodeRequest(
                    req=req, kv_receiver=_LandingReceiver(KVPoll.Transferring)
                )
                decode_req.metadata_buffer_index = 3 + n
                decode_req.hit_prefix = HitPrefixLanding(
                    k_tokens, page_ids=np.arange(k_tokens // 128, dtype=np.int64)
                )
                decode_reqs.append(decode_req)
            queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
            queue.queue = decode_queue(ListKind.PD_RECEIVING, decode_reqs)
            queue.enable_staging = False
            queue.enable_host_receive = False
            queue.enable_deferred_kv_release = False
            queue.gloo_group = (collective, rank)
            queue._poll_with_metadata_gate = partial(
                DecodeTransferQueue._poll_with_metadata_gate,
                queue,
                _group_poll_and_all_reduce,
            )
            queue.req_to_metadata_buffer_idx_allocator = MagicMock()
            queue.tp_rank = rank
            queue.tree_cache = MagicMock()
            queue.metadata_buffers = SimpleNamespace(clear_slot=lambda idx: None)
            queue._clean_hicache_prefetch_resources = MagicMock()
            queue._commit_transfer_to_req = MagicMock()
            queue._record_transfer_failure = MagicMock()
            retirer = leaving_retirer()
            release = retirer.release.side_effect
            retirer.release.side_effect = lambda req, *a, rank=rank, **k: (
                self.log.append(("release", rank)),
                release(req, *a, **k),
            )
            scheduler = MagicMock(request_retirer=retirer)
            scheduler.enable_decode_hicache = False
            scheduler.metrics_reporter.enable_metrics = False
            scheduler.disagg_decode_prealloc_queue.retry_hit_prefix.side_effect = (
                lambda req: req.owner_list._leave([req])
            )
            queue.scheduler = scheduler
            queue.hit_prefix = HitPrefixLandings()
            queue.hit_prefix.lander = lander
            members.append(
                SimpleNamespace(
                    queue=queue,
                    lander=lander,
                    receiver=decode_reqs[0].kv_receiver,
                    decode_req=decode_reqs[0],
                    decode_reqs=decode_reqs,
                    waiting=IndexedReqList(ListKind.WAITING),
                )
            )
        return members

    @staticmethod
    def _pass(members):
        """One transfer-queue pass on every member, each in its own thread."""
        with ThreadPoolExecutor(len(members)) as pool:
            futures = [
                pool.submit(m.queue.move_transferred, m.waiting) for m in members
            ]
            return [future.result(timeout=20) for future in futures]

    def test_random_interleavings_decide_alike_and_free_no_written_page(self):
        """Random transfer, landing and cancel timings on four members: every
        member decides the same, as its polls say, and none frees a row (abort
        or recompute) while its landing can still write it."""
        for seed in range(150):
            rng = random.Random(seed)
            clock = [0]
            members = self._members()
            failing = rng.randrange(4) if rng.random() < 0.3 else None
            unsafe = []
            for m in members:
                m.lander = m.queue.hit_prefix.lander = _ScriptedLander(
                    m.lander.rank, self.log, clock, rng
                )
                m.receiver = m.decode_req.kv_receiver = _ScriptedReceiver(
                    clock,
                    rng.randrange(1, 8),
                    rng.randrange(1, 8) if m.lander.rank == failing else None,
                )
                for exit_ in (
                    m.queue.scheduler.request_retirer.release,
                    m.queue.scheduler.disagg_decode_prealloc_queue.retry_hit_prefix,
                ):
                    leave = exit_.side_effect
                    exit_.side_effect = lambda req, *a, m=m, leave=leave, **k: (
                        unsafe.append(m.lander.rank) if m.lander.writing() else None,
                        leave(req, *a, **k),
                    )
            transferred = [False] * 4
            while any(m.queue.queue for m in members) and clock[0] < 40:
                for rank, reqs in enumerate(self._pass(members)):
                    transferred[rank] |= bool(reqs)
                clock[0] += 1

            outcomes = set()
            for m, done in zip(members, transferred):
                retried = (
                    m.queue.scheduler.disagg_decode_prealloc_queue.retry_hit_prefix
                )
                released = m.queue.scheduler.request_retirer.release
                outcomes.add((done, retried.called, released.called))
                self.assertFalse(m.lander.polled_after_answer, seed)
            self.assertEqual(unsafe, [], seed)
            self.assertEqual(len(outcomes), 1, (seed, outcomes))
            outcome = outcomes.pop()
            self.assertEqual(sum(outcome), 1, (seed, outcome))
            failed = any(m.receiver.poll() == KVPoll.Failed for m in members)
            if outcome[0]:
                self.assertTrue(all(m.lander.final == LAND_DONE for m in members), seed)
            elif outcome[1]:
                self.assertFalse(failed, seed)
                self.assertTrue(
                    any(m.lander.final == LAND_FAILED for m in members), seed
                )
            else:
                self.assertTrue(failed, seed)

    def test_switch_off_takes_no_lander(self):
        """Off, decode takes no lander and polls its receivers as they are."""
        prealloc = DecodePreallocQueue.__new__(DecodePreallocQueue)
        self.assertFalse(prealloc.attach_hit_prefix_lander(_Lander()))
        transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
        receiver = _GateReceiver(KVPoll.Success)
        entry = SimpleNamespace(req=FakeReq(rid="r"), kv_receiver=receiver)
        transfer.queue = decode_queue(ListKind.PD_RECEIVING, [entry])
        transfer.scheduler = SimpleNamespace(enable_decode_hicache=False)
        self.assertEqual(transfer._pollers(), [receiver])

    def test_landing_takes_the_attention_tp_decode_with_a_window(self):
        """A TP4 decode whose pool has the SWA window and the DFLASH draft
        window (two SWA entries) lands; ring, state, PP, radix, a staging
        decode and a unified pool do not."""
        parallel = SimpleNamespace(attn_tp_size=4, attn_cp_size=1, pp_size=1)
        disagg = SimpleNamespace(
            disaggregation_decode_allocation_policy="prefill_complete",
            disaggregation_decode_enable_radix_cache=False,
            disaggregation_decode_host_receive_threshold=1.0,
        )
        refused = {
            "mamba": ([StateType.SWA, StateType.MAMBA], {}, {}),
            "ring": ([StateType.SWA_RING], {}, {}),
            "draft ring": ([StateType.DRAFT_RING, StateType.REQUEST_ROW], {}, {}),
            "dsa indexer": ([StateType.DSA], {}, {}),
            "pp": ([StateType.SWA], {"pp_size": 2}, {}),
            "cp": ([StateType.SWA], {"attn_cp_size": 2}, {}),
            "radix": (
                [StateType.SWA],
                {},
                {"disaggregation_decode_enable_radix_cache": True},
            ),
            "early": (
                [StateType.SWA],
                {},
                {"disaggregation_decode_allocation_policy": "early"},
            ),
        }
        with (
            envs.SGLANG_DISAGG_HIT_PREFIX_FROM_SOURCE.override(True),
            patch("sglang.srt.disaggregation.decode.get_parallel") as get_parallel,
            patch("sglang.srt.disaggregation.decode.get_disagg") as get_disagg,
            patch("sglang.srt.disaggregation.decode.get_memory") as get_memory,
        ):
            get_parallel.return_value = parallel
            get_disagg.return_value = disagg
            get_memory.return_value = SimpleNamespace(enable_unified_memory=False)
            self.assertTrue(
                hit_prefix_landing_enabled(state_types=[StateType.SWA, StateType.SWA])
            )
            with envs.SGLANG_DISAGG_HIT_PREFIX_FROM_SOURCE.override(False):
                self.assertFalse(
                    hit_prefix_landing_enabled(
                        state_types=[StateType.SWA, StateType.SWA]
                    )
                )
            for name, (state_types, p, d) in refused.items():
                with self.subTest(name):
                    get_parallel.return_value = SimpleNamespace(
                        **{**vars(parallel), **p}
                    )
                    get_disagg.return_value = SimpleNamespace(**{**vars(disagg), **d})
                    self.assertFalse(
                        hit_prefix_landing_enabled(state_types=state_types)
                    )
            get_parallel.return_value = parallel
            get_disagg.return_value = disagg
            with (
                self.subTest("decode staging"),
                envs.SGLANG_DISAGG_STAGING_BUFFER.override(True),
            ):
                self.assertFalse(hit_prefix_landing_enabled(state_types=[StateType.SWA]))
            with self.subTest("unified"):
                get_memory.return_value = SimpleNamespace(enable_unified_memory=True)
                self.assertFalse(hit_prefix_landing_enabled(state_types=[StateType.SWA]))

    def test_success_waits_for_the_landing_on_every_member(self):
        """Prefill's transfer is done on all four members and three landed;
        no member admits the request until the fourth landed too."""
        members = self._members()
        for m in members:
            m.receiver._poll = KVPoll.Success
            m.lander.outcome = LAND_DONE
        members[2].lander.outcome = LAND_PENDING

        self.assertEqual(self._pass(members), [[]] * 4)
        for m in members:
            # Started once, at the first poll after the publish, on every member.
            self.assertEqual(m.lander.started, [("r", 256, [0, 1])])
            m.queue._commit_transfer_to_req.assert_not_called()

        members[2].lander.outcome = LAND_DONE
        transferred = self._pass(members)
        for m, reqs in zip(members, transferred):
            self.assertEqual(reqs, [m.decode_req.req])
            m.queue._commit_transfer_to_req.assert_called_once()
            self.assertEqual(len(m.lander.started), 1)

    def test_failed_landing_recomputes_on_every_member(self):
        """One member's landing failed: every member keeps prefill's token and
        recomputes the request, once every member's transfer is done."""
        members = self._members()
        for m in members:
            m.receiver._poll = KVPoll.Success
            m.lander.outcome = LAND_DONE
        members[1].lander.outcome = LAND_FAILED
        members[3].receiver._poll = KVPoll.Transferring

        self.assertEqual(self._pass(members), [[]] * 4)
        for m in members:
            m.queue._commit_transfer_to_req.assert_not_called()
            retry = m.queue.scheduler.disagg_decode_prealloc_queue.retry_hit_prefix
            retry.assert_not_called()

        members[3].receiver._poll = KVPoll.Success
        self.assertEqual(self._pass(members), [[]] * 4)
        for m in members:
            m.queue._commit_transfer_to_req.assert_called_once()
            retry = m.queue.scheduler.disagg_decode_prealloc_queue.retry_hit_prefix
            retry.assert_called_once_with(m.decode_req.req)
            m.queue.scheduler.request_retirer.release.assert_not_called()
            self.assertEqual(list(m.queue.queue.items()), [])

    def test_an_abort_frees_no_page_a_landing_can_still_write(self):
        """An aborted transfer leaves on every member only once every
        member's lander said no read can still write its pages."""
        members = self._members()
        for m in members:
            m.lander.outcome = LAND_PENDING
        self._pass(members)
        members[3].lander.cancel_ok = False
        for m in members:
            m.receiver.abort()

        for _ in range(2):
            self.assertEqual(self._pass(members), [[]] * 4)
            self.assertNotIn("release", [entry[0] for entry in self.log])
            for m in members:
                self.assertEqual(list(m.queue.queue.items()), [m.decode_req])

        members[3].lander.cancel_ok = True
        self._pass(members)
        for m in members:
            self.assertEqual(list(m.queue.queue.items()), [])
            mine = [e for e in self.log if e[1] == m.lander.rank]
            # This member's lander said True before this member freed the row.
            self.assertEqual(
                mine[-2:], [("cancel", m.lander.rank, True), ("release", m.lander.rank)]
            )

    def test_a_transfer_failure_on_one_member_cancels_every_landing(self):
        """Prefill failed one member's transfer while the others still
        receive and land: every member cancels its landing, then fails it."""
        members = self._members()
        for m in members:
            m.lander.outcome = LAND_PENDING
        self._pass(members)
        members[0].receiver._poll = KVPoll.Failed
        members[2].lander.cancel_ok = False

        self.assertEqual(self._pass(members), [[]] * 4)
        self.assertNotIn("release", [entry[0] for entry in self.log])
        self.assertEqual(
            sorted({e[1] for e in self.log if e[0] == "cancel"}), [0, 1, 2, 3]
        )
        members[2].lander.cancel_ok = True
        self._pass(members)
        for m in members:
            self.assertEqual(list(m.queue.queue.items()), [])
            m.queue.scheduler.request_retirer.release.assert_called_once()
            retry = m.queue.scheduler.disagg_decode_prealloc_queue.retry_hit_prefix
            retry.assert_not_called()

    def test_the_landing_starts_once_the_destination_is_out(self):
        """No read writes pages prefill was not yet told of: the landing starts
        at the first transfer poll after the publish, once, on its own pages."""
        decode_req = DecodeRequest(
            req=FakeReq(rid="r"), kv_receiver=_GateReceiver(KVPoll.WaitingForInput)
        )
        decode_req.hit_prefix = HitPrefixLanding(
            256, page_ids=np.arange(2, dtype=np.int64)
        )
        queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
        queue.queue = decode_queue(ListKind.PD_RECEIVING, [decode_req])
        queue.scheduler = SimpleNamespace(enable_decode_hicache=False)
        queue.hit_prefix = HitPrefixLandings()
        queue.hit_prefix.lander = lander = _Lander()
        decode_req.awaiting_publish = True
        queue._pollers()
        decode_req.awaiting_publish = False
        decode_req.pending_metadata = object()
        queue._pollers()
        self.assertEqual(lander.started, [])
        decode_req.pending_metadata = None
        queue._pollers()
        queue._pollers()
        self.assertEqual(lander.started, [("r", 256, [0, 1])])

    def test_every_member_starts_the_same_landings_in_the_same_order(self):
        """The lander numbers the starts on each member alike: every member
        starts the published requests' landings in queue order in the same
        pass, whatever its own transfer poll says, even a failed one."""
        local_polls = (
            (KVPoll.WaitingForInput, KVPoll.Transferring),
            (KVPoll.Failed, KVPoll.Bootstrapping),
            (KVPoll.Success, KVPoll.Failed),
            (KVPoll.Transferring, KVPoll.Success),
        )
        members = self._members(rids=("a", "b"))
        for m, polls in zip(members, local_polls):
            for decode_req, poll in zip(m.decode_reqs, polls):
                decode_req.kv_receiver._poll = poll
        self._pass(members)
        for m in members:
            self.assertEqual([rid for rid, _, _ in m.lander.started], ["a", "b"])

    def test_an_eager_rebind_waits_for_the_landing_to_stop(self):
        """A request voided for an eager recompute frees and rebinds its pages
        once every rank votes; a rank votes only after its landing stopped."""
        landings = HitPrefixLandings()
        landings.lander = _Lander(log=self.log)
        landings.lander.cancel_ok = False
        decode_req = DecodeRequest(req=FakeReq(rid="r"), kv_receiver=None)
        decode_req.hit_prefix = HitPrefixLanding(128, page_ids=np.arange(1))
        landings.start_published([decode_req])
        self.assertEqual(landings.gate(decode_req, _EAGER_RELEASE), KVPoll.Transferring)
        landings.lander.cancel_ok = True
        self.assertEqual(landings.gate(decode_req, _EAGER_RELEASE), _EAGER_RELEASE)
        self.assertTrue(decode_req.hit_prefix.failed)

    def test_a_pick_without_a_freed_prefix_drops_an_earlier_landing(self):
        """A request requeued after an eager rebind is picked again; a room
        whose prefill kept its prefix leaves nothing to land."""
        landings = HitPrefixLandings()
        decode_req = DecodeRequest(
            req=FakeReq(rid="r", disagg_decode_prefix_len=256),
            kv_receiver=SimpleNamespace(released_prefix_len=0),
        )
        decode_req.hit_prefix = HitPrefixLanding(256, state=3)
        self.assertEqual(landings.bind(decode_req), 0)
        self.assertIsNone(decode_req.hit_prefix)
        self.assertEqual(decode_req.req.disagg_decode_prefix_len, 0)

    def test_recompute_room_is_fresh_and_the_same_on_every_member(self):
        """The recompute rebootstraps under a room every member derives alike,
        rid "<rid>-hp", and asks prefill to keep its prefix."""
        rooms, payloads = [], []
        for _ in range(4):
            req = FakeReq(
                rid="r",
                bootstrap_room=7,
                bootstrap_host="prefill",
                disagg_keep_hit_prefix=False,
                disagg_decode_prefix_len=256,
                build_rebootstrap_payload=lambda: {"rid": "r", "bootstrap_room": 0},
            )
            queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
            queue.hit_prefix = HitPrefixLandings()
            queue.tree_cache = MagicMock()
            queue.scheduler = MagicMock()
            queue.add = MagicMock()
            queue.kv_manager = MagicMock()
            with patch("sglang.srt.disaggregation.decode.retract_all", return_value=[]):
                queue.retry_hit_prefix(req)
            queue.add.assert_called_once_with(req, is_rebootstrap=True)
            self.assertTrue(req.disagg_keep_hit_prefix)
            self.assertEqual(req.disagg_decode_prefix_len, 0)
            rooms.append(req.bootstrap_room)
            queue._submit_prefill_recompute(DecodeRequest(req=req, kv_receiver=None))
            payloads.append(queue.kv_manager.submit_prefill_recompute.call_args.args[1])
        self.assertEqual(len(set(rooms)), 1)
        self.assertNotIn(rooms[0], (0, 7))
        self.assertEqual(
            payloads,
            [{"rid": "r-hp", "bootstrap_room": 0, "disagg_keep_hit_prefix": True}] * 4,
        )


if __name__ == "__main__":
    unittest.main()
