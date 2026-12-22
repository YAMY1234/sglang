"""Exercise the allocation policy through production transport and queue methods."""

import inspect
import itertools
import pickle
import threading
import time
import unittest
from collections import defaultdict, deque
from contextlib import contextmanager, nullcontext
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from queue import Queue
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch
import zmq

from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
from sglang.srt.arg_groups.serving_hook import handle_other_validations
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.bootstrap import ClosingRooms, DeferredBootstrap
from sglang.srt.disaggregation.common.conn import (
    CommonKVReceiver,
    KVTransferError,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.common.utils import TransferKVChunk, unpack_int_lists
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    DecodeRequest,
    DecodeTransferQueue,
    HybridMambaDecodeReqToTokenPool,
)
from sglang.srt.disaggregation.fake.conn import FakeKVSender
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
    MooncakeKVReceiver,
    MooncakeKVSender,
    TransferInfo,
    _RoomSends,
)
from sglang.srt.disaggregation.prefill import (
    SchedulerDisaggregationPrefillMixin,
    _new_release_stats,
)
from sglang.srt.disaggregation.utils import (
    DisaggregationMode,
    poll_and_all_reduce_state_last,
)
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import AbortReq, PPLoadVerdictReq
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ReqKvInfo
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
)
from sglang.srt.mem_cache.kv_cache_configurator import decode_mamba_state_last_extra
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, ReqToTokenPool
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestAllocationConfiguration(CustomTestCase):
    def test_unsupported_modes_fail_explicitly(self):
        combinations = [
            {"disaggregation_mode": "null"},
            {"disaggregation_transfer_backend": "nixl"},
            {"tp_size": 2},
            {"pp_size": 2},
            {"disaggregation_mode": "decode", "pp_size": 2},
            {"attn_cp_size": 2},
            {"dcp_size": 2},
            {"enable_hisparse": True},
            {
                "disaggregation_mode": "decode",
                "disaggregation_decode_host_receive_threshold": 0.5,
            },
            {"enable_pdmux": True},
            {"enable_pd_role_switch": True},
            {"language_only": True},
            {
                "enable_hierarchical_cache": True,
                "hicache_write_policy": "write_through",
            },
            {
                "disaggregation_mode": "decode",
                "disaggregation_decode_enable_radix_cache": True,
            },
        ]
        for changed in combinations:
            with self.subTest(changed=changed):
                values = dict(
                    model_path="dummy",
                    disaggregation_mode="prefill",
                    disaggregation_decode_allocation_policy="prefill_complete",
                )
                values.update(changed)
                with self.assertRaisesRegex(ValueError, "prefill_complete"):
                    handle_pd_disaggregation(ServerArgs(**values))

    def test_pipelined_prefill_and_attention_tp_dcp_decode_are_accepted(self):
        # K3.1 shape: PP8 TP1 prefill, TP16 attention-DP4 DCP4 decode.
        prefill = ServerArgs(
            model_path="dummy",
            disaggregation_mode="prefill",
            disaggregation_decode_allocation_policy="prefill_complete",
            pp_size=8,
        )
        with envs.SGLANG_PP_PD_PREFILL_RELEASE_RELAY.override(True):
            handle_pd_disaggregation(prefill)
        handle_other_validations(prefill)
        self.assertEqual(resolving_view(prefill).optimistic_prefill_attempts, 1)
        handle_pd_disaggregation(
            ServerArgs(
                model_path="dummy",
                disaggregation_mode="decode",
                disaggregation_decode_allocation_policy="prefill_complete",
                tp_size=16,
                dp_size=4,
                enable_dp_attention=True,
                dcp_size=4,
            )
        )


class TestAllocationIntegration(CustomTestCase):
    # The decode endpoints the transfer worker concludes to (its dst_ranks_infos).
    TARGETS = [("decode", 2)]

    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="prefill_complete"
        )
        override.install()
        self.addCleanup(override.restore)
        self.wire = deque()
        self.prefill = self.manager("prefill", 1)
        self.decode = self.manager("decode", 2)
        self.endpoints = {("prefill", 1): self.prefill, ("decode", 2): self.decode}

    def manager(self, ip, port):
        mgr = MooncakeKVManager.__new__(MooncakeKVManager)
        mgr.local_ip, mgr.rank_port = ip, port
        mgr.pp_rank, mgr.pp_size = 0, 1
        mgr.request_status = {}
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr.waiting_timeout = 5
        mgr.bootstrap_timeout = 3
        mgr.req_to_decode_prefix_len = {}
        mgr.transfer_infos = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr.required_prefill_response_num_table = {}
        mgr.prefill_response_tracker = defaultdict(set)
        mgr.addr_to_rooms_tracker = defaultdict(set)
        mgr.defer_decode_allocation = True
        mgr.deferred_bootstrap = DeferredBootstrap(8) if ip == "prefill" else None
        mgr.closing_rooms = ClosingRooms(8) if ip == "decode" else None
        mgr.enable_trace = False
        mgr.enable_staging = False
        mgr.is_dummy_cp_rank = False
        mgr._staging_outstanding = {}
        mgr._room_sends = {}
        mgr._prefill_unique_rank = Mock(return_value=0)
        mgr.get_session_id = Mock(return_value="decode-session")
        mgr._send_multipart_locked = lambda endpoint, msg, **kw: self.wire.append(
            (endpoint, msg)
        )
        return mgr

    def flush(self):
        while self.wire:
            endpoint, msg = self.wire.popleft()
            if endpoint == "tcp://prefill:1":
                self.prefill._handle_bootstrap_message(msg)
            else:
                self.assertEqual(endpoint, "tcp://decode:2")
                if self.decode.handle_room_closed(msg):
                    continue
                room, status, rank, reason = self.decode.parse_kv_status_message(msg)
                self.decode.apply_prefill_status(
                    bootstrap_room=room,
                    status=status,
                    prefill_rank=rank,
                    failure_reason=reason,
                )

    def sender(self, room=1):
        return MooncakeKVSender(self.prefill, "prefill:8998", room)

    def receiver(self, room=1, policy="prefill_complete"):
        receiver = MooncakeKVReceiver(self.decode, "prefill:8998", room)
        receiver.bootstrap_infos = [{"rank_ip": "prefill", "rank_port": 1}]
        self.decode.prefill_info_table = {
            receiver.bootstrap_addr: PrefillServerInfo(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=1,
                page_size=1,
                kv_cache_dtype=None,
                follow_bootstrap_room=True,
                decode_allocation_policy=policy,
                target_tp_rank=0,
                target_tp_ranks=[0],
                target_cp_ranks=[0],
                target_pp_ranks=[0],
                required_dst_info_num=1,
                required_prefill_response_num=1,
            )
        }
        sock = SimpleNamespace(
            send_multipart=lambda msg: self.wire.append(("tcp://prefill:1", msg))
        )
        receiver._connect_to_bootstrap_server = Mock(
            return_value=(sock, threading.Lock())
        )
        with patch.object(receiver, "_setup_bootstrap_infos"):
            receiver.init(0)
        return receiver

    def test_receiver_hides_allocatable_status_until_source_finishes(self):
        sender, receiver = self.sender(), self.receiver()
        self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
        sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)

    def test_shared_receive_wrapper_preserves_native_abort_and_metadata(self):
        sender = self.sender()
        bootstrap = [b"BOOTSTRAP", b"1", b"decode", b"2"]
        abort = [b"ABORT", b"1", b"decode", b"2"]
        metadata = [b"1", b"decode", b"2", b"session", b"indices"]
        sock = Mock(recv_multipart=Mock(side_effect=[bootstrap, abort, metadata]))
        recv = self.prefill._make_worker_recv(sock)
        self.assertIsNone(recv())
        self.assertEqual(recv(), abort)
        self.assertEqual(sender.poll(), KVPoll.Failed)
        self.assertEqual(recv(), metadata)

    def test_repeated_transfers_reuse_room_after_success_cleanup(self):
        retired = []
        for receiver_first in (True, False, True):
            with self.subTest(receiver_first=receiver_first, iteration=len(retired)):
                if receiver_first:
                    receiver = self.receiver()
                    self.flush()
                    sender = self.sender()
                else:
                    sender, receiver = self.sender(), self.receiver()
                    self.flush()
                self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
                for old_sender, old_receiver in retired:
                    old_sender.clear()
                    old_sender.abort()
                    old_receiver.clear()
                    self.decode._fail_prefill_recompute(old_receiver, "late HTTP error")
                self.assertEqual(sender.poll(), KVPoll.Bootstrapping)
                self.assertNotIn(1, self.decode.failure_records)
                sender.mark_prefill_complete()
                self.flush()
                self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
                # Duplicate control registration must not enqueue another ready
                # message that could outlive the transfer's completion.
                self.prefill._handle_bootstrap_message(
                    [b"BOOTSTRAP", b"1", b"decode", b"2"]
                )
                self.assertEqual(list(self.wire), [])
                self.prefill.conclude_transfer(
                    bootstrap_room=1, status=KVPoll.Success, targets=self.TARGETS
                )
                self.flush()
                # Decode hears the KV landed before prefill releases the room.
                self.assertEqual(receiver.poll(), KVPoll.Success)
                self.assertEqual(sender.poll(), KVPoll.Success)
                receiver.clear()
                self.assertTrue(self.decode.closing_rooms.closing(1))
                sender.clear()
                self.flush()
                self.assertFalse(self.decode.closing_rooms.closing(1))
                self.assertNotIn(1, self.prefill.deferred_bootstrap.rooms)
                self.assertNotIn(1, self.prefill.request_status)
                self.assertEqual(list(self.wire), [])
                retired.append((sender, receiver))

    def test_sender_abort_fails_decoder_before_metadata(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.abort()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Failed)
        sender.clear()
        self.assertIsNone(self.prefill.deferred_bootstrap.rooms[1].owner)

    def test_fake_warmup_sender_never_registers_deferred_bootstrap(self):
        sender = FakeKVSender(self.prefill, "fake:0", 0)
        sender.init(0)
        sender.mark_prefill_complete()
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)
        sender.send([])
        self.assertEqual(sender.poll(), KVPoll.Success)
        self.assertEqual(self.prefill.deferred_bootstrap.rooms, {})
        self.assertEqual(list(self.wire), [])

    def test_mismatched_peer_fails_request_before_destination_registration(self):
        receiver = self.receiver()
        self.decode.prefill_info_table = {
            receiver.bootstrap_addr: PrefillServerInfo(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=1,
                page_size=1,
                kv_cache_dtype=None,
                follow_bootstrap_room=True,
                decode_allocation_policy="early",
            )
        }
        with patch.object(receiver, "_setup_bootstrap_infos") as setup:
            CommonKVReceiver.init(receiver, 0)
        self.assertEqual(receiver.conclude_state, KVPoll.Failed)
        self.assertIn("policy mismatch", self.decode.failure_records[1])
        setup.assert_not_called()

    def test_scheduler_does_not_reserve_request_rows_for_unready_prefill(self):
        sender, receiver = self.sender(), self.receiver()
        req = SimpleNamespace(
            rid="req",
            bootstrap_room=1,
            finished_reason=None,
            return_logprob=False,
            time_stats=MagicMock(),
        )
        entry = DecodeRequest(req=req, kv_receiver=receiver)
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.queue, queue.pending_reqs = [entry], []
        queue.rebootstraps_waiting_close = []
        queue.pp_size, queue.tp_rank = 1, 0
        queue.gloo_group = object()
        queue._resolve_pending_reqs = Mock()
        queue._uses_swa_tail_prealloc = Mock(return_value=False)
        queue.token_to_kv_pool_allocator = SimpleNamespace(
            prealloc_fits_assumes_reclaim=Mock(return_value=False)
        )
        queue._allocatable_token_budgets = Mock(return_value=100000)
        queue._hicache_pending_restore_tokens = Mock(return_value=0)
        queue.scheduler = SimpleNamespace(
            running_batch=SimpleNamespace(reqs=[]),
            enable_priority_scheduling=False,
            enable_hisparse=False,
            enable_lora=False,
            metrics_reporter=SimpleNamespace(enable_metrics=False),
        )
        queue.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=Mock(return_value=1)
        )
        queue.req_to_token_pool = SimpleNamespace(available_size=Mock(return_value=0))
        with patch(
            "sglang.srt.disaggregation.decode.poll_and_all_reduce",
            side_effect=lambda receivers, group: [r.poll() for r in receivers],
        ):
            self.assertEqual(queue.pop_preallocated(), ([], []))
            self.flush()
            self.assertFalse(entry.waiting_for_input)
            queue.req_to_metadata_buffer_idx_allocator.available_size.assert_not_called()
            queue.req_to_token_pool.available_size.assert_not_called()
            sender.mark_prefill_complete()
            self.flush()
            self.assertEqual(queue.pop_preallocated(), ([], []))
        self.assertTrue(entry.waiting_for_input)
        queue.req_to_metadata_buffer_idx_allocator.available_size.assert_called_once()
        queue.req_to_token_pool.available_size.assert_called_once()
        self.assertEqual(queue.queue, [entry])
        # The readied request waited on a request row, not on KV tokens.
        self.assertEqual(
            (queue._prealloc_blocked_slot, queue._prealloc_blocked_tokens), (1, 0)
        )

    def test_decode_headroom_subtracts_readied_backlog_and_resends_until_taken(self):
        def entry(tokens, ready):
            req = SimpleNamespace(origin_input_ids=[0] * tokens, output_ids=[])
            return SimpleNamespace(req=req, waiting_for_input=ready)

        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.queue = [entry(300, True), entry(500, False)]
        queue.req_to_token_pool = SimpleNamespace(available_size=Mock(return_value=3))
        queue.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=Mock(return_value=5)
        )
        publish = Mock(return_value=True)
        queue.kv_manager = SimpleNamespace(
            publish_decode_headroom=publish, connection_pool={"p0": []}
        )
        # Only readied rooms wait for an allocation, in tokens and in request slots.
        queue._publish_headroom(1000)
        queue._publish_headroom(1000)
        publish.assert_called_once_with(700, 2)
        # A dropped report is sent again even though the value did not change.
        publish.return_value = False
        queue._publish_headroom(900)
        publish.return_value = True
        queue._publish_headroom(900)
        queue._publish_headroom(900)
        # No free request row, or less KV than the backlog: that part offers nothing.
        queue.req_to_token_pool.available_size.return_value = 1
        queue._publish_headroom(900)
        queue.req_to_token_pool.available_size.return_value = 3
        queue._publish_headroom(200)
        self.assertEqual(
            [c.args for c in publish.call_args_list[1:]],
            [(600, 2), (600, 2), (600, 0), (0, 2)],
        )
        # Destinations sent since the last report: reported again, so prefill learns
        # the report counts them; a dropped one is retried.
        queue._headroom_dsts += 1
        publish.return_value = False
        queue._publish_headroom(200)
        publish.return_value = True
        queue._publish_headroom(200)
        queue._publish_headroom(200)
        self.assertEqual(
            [c.args for c in publish.call_args_list[5:]], [(0, 2), (0, 2)]
        )
        # A prefill peer registered since the last report has none from this DP yet: it
        # gets one with the value unchanged.
        queue.kv_manager.connection_pool["p1"] = []
        queue._publish_headroom(200)
        queue._publish_headroom(200)
        self.assertEqual([c.args for c in publish.call_args_list[7:]], [(0, 2)])
        # A hybrid pool also needs a mamba state plus its tracking slots per request.
        pool = HybridReqToTokenPool.__new__(HybridReqToTokenPool)
        pool.available_size = Mock(return_value=8)
        pool.mamba_initial_tracking_slots = 1
        pool.mamba_allocator = SimpleNamespace(
            schedulable_available_size=Mock(return_value=5)
        )
        queue.req_to_token_pool = pool
        self.assertEqual(queue._free_request_slots(), 2)
        # Mamba state last binds the mamba slot at KV landing: rows and metadata only.
        queue.mamba_state_last = True
        self.assertEqual(queue._free_request_slots(), 5)

    def test_exhausted_optimistic_attempt_follows_allocation_policy(self):
        override = get_context().override_server_args(
            optimistic_prefill_attempts=1,
            disaggregation_decode_allocation_policy="prefill_complete",
        )
        override.install()
        self.addCleanup(override.restore)
        req = SimpleNamespace(
            rid="retry",
            cache_request_handle=CacheRequestHandle(rid="retry", attempt_id=0),
            prefill_attempt_count=1,
            output_ids=[42],
            skip_radix_cache_insert=False,
            kv=SimpleNamespace(cache_protected_len=16),
            full_untruncated_fill_ids=list(range(32)),
            _compute_max_prefix_len=Mock(return_value=31),
            storage_prefetch_retry_attempts=3,
            storage_prefetch_last_match_len=8,
            metadata_buffer_index=0,
            reset_for_retract=Mock(),
            advance_cache_request_handle=Mock(),
            time_stats=MagicMock(),
        )
        scheduler = SimpleNamespace(
            tree_cache=Mock(supports_mamba=Mock(return_value=False)),
            clear_pending_chunk_send=Mock(),
            waiting_queue=[],
            disagg_prefill_bootstrap_queue=SimpleNamespace(queue=[]),
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            processed_tokens_counter=0,
            req_to_metadata_buffer_idx_allocator=Mock(),
        )
        with (
            patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
            patch("sglang.srt.disaggregation.prefill.release_kv_cache"),
        ):
            SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                scheduler, req
            )
            self.assertEqual(scheduler.waiting_queue, [req])
            self.assertEqual(scheduler.disagg_prefill_bootstrap_queue.queue, [])
            self.assertEqual(req.prefill_attempt_count, 2)
            self.assertEqual(list(req.output_ids), [])
            self.assertTrue(req.pending_bootstrap)
            self.assertEqual(req.storage_prefetch_retry_attempts, 0)
            self.assertEqual(req.storage_prefetch_last_match_len, 16)
            scheduler.req_to_metadata_buffer_idx_allocator.free.assert_not_called()

            with get_context().override_server_args(
                disaggregation_decode_allocation_policy="early"
            ):
                scheduler.waiting_queue.clear()
                SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                    scheduler, req
                )
            self.assertEqual(scheduler.waiting_queue, [])
            self.assertEqual(scheduler.disagg_prefill_bootstrap_queue.queue, [req])
            self.assertEqual(req.metadata_buffer_index, -1)
            scheduler.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(
                0
            )

    def test_requeued_optimistic_request_keeps_multimodal_inputs(self):
        """A yielded optimistic prefill is retried, so it must keep its media.

        The requeue used to go through the scheduler's abort release, which
        also drops the request's multimodal inputs. The retry then prefilled
        image placeholder ids with no image features to embed and crashed in
        the embedding lookup. The requeue must still finish the cache attempt.
        """
        override = get_context().override_server_args(optimistic_prefill_attempts=3)
        override.install()
        self.addCleanup(override.restore)

        class _Req:
            release_mm_inputs_on_abort = Req.release_mm_inputs_on_abort

        req = _Req()
        req.rid = "retry-mm"
        req.cache_request_handle = CacheRequestHandle(rid="retry-mm", attempt_id=0)
        req.session = None
        req.multimodal_inputs = Mock()
        req.prefill_attempt_count = 0
        req.output_ids = [42]
        req.skip_radix_cache_insert = False
        req.kv = SimpleNamespace(cache_protected_len=16)
        req.full_untruncated_fill_ids = list(range(32))
        req._compute_max_prefix_len = Mock(return_value=31)
        req.storage_prefetch_retry_attempts = 0
        req.storage_prefetch_last_match_len = None
        req.reset_for_retract = Mock()
        req.advance_cache_request_handle = Mock()
        req.time_stats = MagicMock()
        scheduler = SimpleNamespace(
            tree_cache=Mock(supports_mamba=Mock(return_value=False)),
            clear_pending_chunk_send=Mock(),
            waiting_queue=[],
            disagg_prefill_bootstrap_queue=SimpleNamespace(queue=[]),
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            processed_tokens_counter=0,
        )
        scheduler._release_aborted_request = MethodType(
            Scheduler._release_aborted_request, scheduler
        )
        with (
            patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
            patch("sglang.srt.disaggregation.prefill.release_kv_cache"),
        ):
            SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                scheduler, req
            )

        self.assertEqual(scheduler.waiting_queue, [req])
        self.assertIsNotNone(req.multimodal_inputs)
        req.multimodal_inputs.release_features.assert_not_called()
        scheduler.tree_cache.finish.assert_called_once_with(
            req.cache_request_handle, CacheRequestOutcome.ABORT
        )

    def test_chunked_prefill_does_not_yield_for_decode_admission(self):
        for policy in ("early", "prefill_complete"):
            for overlap in (False, True):
                with self.subTest(policy=policy, overlap=overlap):
                    override = get_context().override_server_args(
                        disaggregation_decode_allocation_policy=policy
                    )
                    override.install()
                    try:
                        req = Mock(finished_reason=None, to_finish=None)
                        scheduler = SimpleNamespace(
                            chunked_req=req,
                            tree_cache=Mock(),
                            enable_overlap=overlap,
                            check_bootstrap=Mock(return_value=False),
                            has_bootstrapped_waiting_req=Mock(return_value=True),
                            optimistic_release_and_requeue=Mock(),
                        )
                        scheduler.checkpoint_disagg_prefill = MethodType(
                            SchedulerDisaggregationPrefillMixin.checkpoint_disagg_prefill,
                            scheduler,
                        )
                        running = SimpleNamespace(batch_is_full=True)
                        with patch(
                            "sglang.srt.disaggregation.prefill.checkpoint_kv_cache"
                        ):
                            SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
                                scheduler, None, running
                            )
                        if policy == "prefill_complete":
                            self.assertIs(scheduler.chunked_req, req)
                            self.assertFalse(running.batch_is_full)
                            scheduler.optimistic_release_and_requeue.assert_not_called()
                        else:
                            self.assertIsNone(scheduler.chunked_req)
                            self.assertEqual(
                                scheduler.optimistic_release_and_requeue.call_count,
                                0 if overlap else 1,
                            )
                    finally:
                        override.restore()

    def inflight_scheduler(self, reqs):
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler.tree_cache = Mock()
        scheduler.scheduler_stage_metrics = None
        scheduler.disagg_prefill_inflight_queue = list(reqs)
        scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = object()
        scheduler.output_streamer = Mock()
        scheduler.send_kv_chunk = Mock()
        enter_scope(
            self,
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
                side_effect=lambda senders, *groups: [s.poll() for s in senders],
            ),
        )
        enter_scope(
            self, patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache")
        )
        return scheduler

    def test_a_dead_mooncake_worker_stops_the_prefill_instance_at_the_next_pass(self):
        """QLOCK (W1): a P-side mooncake worker (transfer worker, bootstrap thread) that
        ends by an exception records it, and the scheduler raises it with the worker's
        traceback at its next pass, inflight requests or not. A worker that returns
        (teardown's sentinel) stops nothing. No timer is involved."""
        for f in (MooncakeKVManager.__init__, MooncakeKVManager.start_prefill_thread):
            self.assertIn("target=self._fatal_to_instance", inspect.getsource(f))
        mgr = SimpleNamespace(worker_failure=None)
        run = MethodType(MooncakeKVManager._fatal_to_instance, mgr)
        scheduler = self.inflight_scheduler([])
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_manager=mgr, queue=[]
        )
        t = threading.Thread(target=run, args=("mooncake transfer worker 3", lambda: None))
        t.start()
        t.join()
        self.assertEqual(scheduler.process_disagg_prefill_inflight_queue(), [])

        def worker():
            raise ValueError("batch_transfer_sync exploded")

        with patch("threading.excepthook"):  # (the thread's own report)
            t = threading.Thread(target=run, args=("mooncake transfer worker 3", worker))
            t.start()
            t.join()
        with self.assertRaises(RuntimeError) as cm:
            scheduler.process_disagg_prefill_inflight_queue()
        msg = str(cm.exception)
        self.assertIn("mooncake transfer worker 3 ended by an exception", msg)
        self.assertIn("Traceback", msg)
        self.assertIn("ValueError: batch_transfer_sync exploded", msg)

    def test_completed_prefill_parks_until_normal_pointer_handshake(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        # Decode may reserve KV now, but prefill still has no destination indices.
        self.assertEqual(sender.poll(), KVPoll.Bootstrapping)
        req = SimpleNamespace(
            rid="parked",
            disagg_kv_sender=sender,
            pending_bootstrap=True,
            prefill_attempt_count=1,
            skip_radix_cache_insert=False,
            wd_pending=False,
        )
        scheduler = self.inflight_scheduler([req])
        scheduler.req_to_token_pool = SimpleNamespace(available_size=lambda: 0)
        scheduler.waiting_queue = [Mock()]

        def finalize(r):
            r.pending_bootstrap = False
            return True

        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            finalize_bootstrap=Mock(side_effect=finalize)
        )
        self.assertEqual(scheduler.process_disagg_prefill_inflight_queue(), [])
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])
        scheduler.send_kv_chunk.assert_not_called()
        # This is the existing metadata-received transition, not readiness.
        self.prefill.update_status(1, KVPoll.WaitingForInput)
        self.assertEqual(scheduler.process_disagg_prefill_inflight_queue(), [])
        scheduler.send_kv_chunk.assert_called_once_with(req, last_chunk=True)
        self.assertFalse(req.pending_bootstrap)

    def test_parked_prefill_reclaims_only_one_slot(self):
        reqs = [Req(str(i), "", [1], SamplingParams()) for i in range(2)]
        for i, req in enumerate(reqs):
            req.pending_bootstrap = True
            req.disagg_kv_sender = self.sender(room=i + 1)
        scheduler = self.inflight_scheduler(reqs)
        pool = scheduler.req_to_token_pool = ReqToTokenPool(2, 2, "cpu", False)
        pool.alloc(reqs)
        scheduler.waiting_queue = []
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(queue=[])
        scheduler.optimistic_release_and_requeue = Mock(side_effect=pool.free)
        with get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        ):
            scheduler.process_disagg_prefill_inflight_queue()
            self.assertEqual(scheduler.disagg_prefill_inflight_queue, reqs)

            scheduler.waiting_queue.append(object())
            scheduler.process_disagg_prefill_inflight_queue()
            self.assertEqual(scheduler.disagg_prefill_inflight_queue, reqs[1:])
            self.assertEqual(pool.available_size(), 1)

            scheduler.process_disagg_prefill_inflight_queue()
            scheduler.optimistic_release_and_requeue.assert_called_once_with(reqs[0])

    def test_room_closed_is_sent_once_after_all_sender_state_is_cleared(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=self.TARGETS
        )
        self.assertEqual(sender.poll(), KVPoll.Success)
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)
        receiver.clear()
        self.prefill.req_to_decode_prefix_len[1] = 0
        self.prefill.transfer_infos[1] = {}
        send = self.prefill.send_room_closed
        next_transfer = []

        def closed(targets, room):
            for table in (
                self.prefill.deferred_bootstrap.rooms,
                self.prefill.request_status,
                self.prefill.req_to_decode_prefix_len,
                self.prefill.transfer_infos,
            ):
                self.assertNotIn(1, table)
            send(targets, room)
            self.flush()
            self.assertFalse(self.decode.closing_rooms.closing(1))
            # Resume immediately, before the old clear() call even returns.
            new_sender, new_receiver = self.sender(), self.receiver()
            self.flush()
            next_transfer.extend((new_sender, new_receiver))

        self.prefill.send_room_closed = Mock(side_effect=closed)
        self.prefill.send_kv_status_message = Mock()
        sender.clear()
        sender.clear()
        self.prefill.send_room_closed.assert_called_once()
        # Closing the room never reports a transfer status.
        self.prefill.send_kv_status_message.assert_not_called()
        new_sender, new_receiver = next_transfer
        self.assertIs(self.prefill.deferred_bootstrap.rooms[1].owner, new_sender)
        self.assertEqual(new_receiver.poll(), KVPoll.Bootstrapping)
        self.assertTrue(self.decode.closing_rooms.closing(1))
        self.assertEqual(list(self.wire), [])

    def test_worker_cleanup_finishes_before_sender_can_report_success(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        mgr = self.prefill
        mgr._staging_outstanding = defaultdict(int)
        mgr.session_lock = threading.Lock()
        mgr.failed_sessions = set()
        mgr.state_layout_rejections = {}
        mgr.state_strides_validated = set()
        mgr.enable_deferred_decode_kv_release = True
        mgr.decode_kv_args_table = {
            "session": SimpleNamespace(requires_dcp_relayout=False, dst_aux_ptrs=[])
        }
        mgr._get_dsa_cache_transfer_skip_flags = Mock(return_value=(False, False))
        mgr.send_aux = Mock(return_value=0)
        mgr.transfer_infos[1] = {
            "session": SimpleNamespace(
                is_dummy=False,
                mooncake_session_id="session",
                dst_kv_indices=[],
                dst_device_kv_indices=None,
                endpoint="decode",
                dst_port=2,
                room=1,
                required_dst_info_num=1,
            )
        }
        cleanup_observed = []

        def during_cleanup(room, default=None):
            # The worker has finished writes and decremented its counter, but
            # is still deleting room-indexed state. Force a scheduler poll here.
            self.assertEqual(mgr._staging_outstanding[room], 0)
            self.assertEqual(sender.poll(), KVPoll.Transferring)
            self.flush()
            # The writes are done: decode may start, but not reuse the room.
            self.assertEqual(receiver.poll(), KVPoll.Success)
            self.assertTrue(self.decode.closing_rooms.closing(room))
            cleanup_observed.append(room)

        mgr.req_to_decode_prefix_len = SimpleNamespace(pop=during_cleanup)
        chunk = TransferKVChunk(
            room=1,
            index_slice=slice(0, 0),
            prefill_kv_indices=[],
            is_last_chunk=True,
            state_indices=None,
            prefill_aux_index=0,
        )
        mgr.transfer_worker(Mock(get=Mock(side_effect=[chunk, None])), None)
        self.assertEqual(cleanup_observed, [1])
        self.assertNotIn(1, mgr._staging_outstanding)
        self.assertEqual(sender.poll(), KVPoll.Success)
        mgr.req_to_decode_prefix_len = {}
        sender.clear()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)
        self.assertFalse(self.decode.closing_rooms.closing(1))

    def test_an_abort_during_a_jobs_transfer_ends_the_room_only_when_the_job_ends(self):
        # T16. abort() fails the room while the worker is inside its first chunk's
        # transfer: the room's sends have not ended (whatever its status says) until
        # that job ends; the queued last chunk is then dropped, and they have.
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        mgr = self.prefill
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr._xt_interval = 0
        mgr._staging_outstanding = defaultdict(int)
        mgr.session_lock = threading.Lock()
        mgr.failed_sessions = set()
        mgr.state_layout_rejections = {}
        mgr.state_strides_validated = set()
        mgr.enable_deferred_decode_kv_release = True
        mgr.settle_diag = None
        mgr.decode_kv_args_table = {
            "decode:2": SimpleNamespace(requires_dcp_relayout=False, dst_aux_ptrs=[])
        }
        mgr.send_aux = Mock(return_value=0)
        mgr.transfer_infos[1] = {
            "decode:2": SimpleNamespace(
                is_dummy=False,
                mooncake_session_id="decode:2",
                dst_kv_indices=[],
                dst_device_kv_indices=None,
                endpoint="decode",
                dst_port=2,
                room=1,
                required_dst_info_num=1,
            )
        }
        jobs = []
        mgr.transfer_queues = [SimpleNamespace(put=jobs.append)]
        for last in (False, True):
            mgr.add_transfer_request(
                1, np.empty(0, dtype=np.int32), slice(0, 0), last, aux_index=0
            )
        self.assertFalse(mgr.room_sends_ended(1))
        in_flight = []

        def transferring(info):
            # Inside the first job's transfer.
            if not in_flight:
                sender.abort()
                in_flight.append(mgr.room_sends_ended(1))
            return False, False

        mgr._get_dsa_cache_transfer_skip_flags = Mock(side_effect=transferring)
        mgr.transfer_worker(Mock(get=Mock(side_effect=[*jobs, None])), None)
        self.assertEqual(mgr.request_status[1], KVPoll.Failed)
        self.assertEqual(in_flight, [False])
        # The last chunk was dropped, never transferred.
        mgr._get_dsa_cache_transfer_skip_flags.assert_called_once()
        mgr.send_aux.assert_not_called()
        self.assertTrue(mgr.room_sends_ended(1))
        sender.clear()
        self.assertNotIn(1, mgr._room_sends)

    def test_recompute_http_error_after_success_before_retirement_is_ignored(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=self.TARGETS
        )
        self.assertEqual(sender.poll(), KVPoll.Success)
        sender.clear()
        self.flush()
        # Success is in the status table, but the scheduler has not polled it.
        self.assertIsNone(receiver.conclude_state)
        self.decode._fail_prefill_recompute(receiver, "late HTTP timeout")
        self.assertEqual(receiver.poll(), KVPoll.Success)
        self.assertNotIn(1, self.decode.failure_records)

    def test_receiver_retirement_waits_for_recompute_error_callback(self):
        receiver = self.receiver()
        error_started = threading.Event()
        finish_error = threading.Event()
        retirement_started = threading.Event()
        record_failure = self.decode.record_failure

        def delayed_failure(room, reason):
            error_started.set()
            if not finish_error.wait(timeout=5):
                raise TimeoutError("test did not release the error callback")
            record_failure(room, reason)

        def retire():
            retirement_started.set()
            receiver.clear()

        self.decode.record_failure = delayed_failure
        with ThreadPoolExecutor(max_workers=2) as executor:
            error = executor.submit(
                self.decode._fail_prefill_recompute, receiver, "HTTP error"
            )
            try:
                self.assertTrue(error_started.wait(timeout=5))
                retirement = executor.submit(retire)
                self.assertTrue(retirement_started.wait(timeout=5))
                with self.assertRaises(TimeoutError):
                    retirement.result(timeout=0.05)
            finally:
                finish_error.set()
            error.result(timeout=5)
            retirement.result(timeout=5)
        self.assertFalse(receiver._owns_bootstrap_room)
        self.assertEqual(self.decode.failure_records[1], "HTTP error")

    def test_rebootstrap_dispatch_precedes_ready_without_allocating(self):
        receiver = self.receiver()
        receiver.init = Mock()
        req = SimpleNamespace(
            bootstrap_host="prefill",
            build_rebootstrap_payload=lambda: {"rid": "resume"},
        )
        entry = DecodeRequest(req=req, kv_receiver=receiver, is_rebootstrap=True)
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        dispatched = []
        queue.kv_manager = SimpleNamespace(
            submit_prefill_recompute=lambda r, payload: dispatched.append((r, payload))
        )
        queue._init_receiver(entry, 0)
        self.assertEqual(dispatched, [(receiver, {"rid": "resume"})])
        self.assertFalse(entry.waiting_for_input)
        self.assertEqual(req.disagg_prefill_dp_rank, 0)

    def test_rebootstrap_dispatches_once_across_init_and_metadata(self):
        for policy in ("early", "prefill_complete"):
            with self.subTest(policy=policy):
                override = get_context().override_server_args(
                    disaggregation_decode_allocation_policy=policy
                )
                override.install()
                try:
                    receiver = Mock(conclude_state=None)
                    req = SimpleNamespace(
                        bootstrap_host="prefill",
                        build_rebootstrap_payload=lambda: {"rid": "resume"},
                        time_stats=Mock(),
                    )
                    entry = DecodeRequest(
                        req=req, kv_receiver=receiver, is_rebootstrap=True
                    )
                    queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
                    queue.kv_manager = Mock()
                    queue.req_to_metadata_buffer_idx_allocator = Mock()
                    queue._transfer_page_indices = Mock(return_value=[0])
                    queue.transfer_queue = SimpleNamespace(enable_staging=False)
                    queue._num_published_destinations = 0
                    events = Mock()
                    events.attach_mock(receiver.send_metadata, "metadata")
                    events.attach_mock(
                        queue.kv_manager.submit_prefill_recompute, "recompute"
                    )
                    queue._init_receiver(entry, 0)
                    queue._send_kv_metadata(entry, [0], 1)
                    queue.kv_manager.submit_prefill_recompute.assert_called_once_with(
                        receiver, {"rid": "resume"}
                    )
                    self.assertEqual(
                        [event[0] for event in events.mock_calls],
                        ["metadata", "recompute"]
                        if policy == "early"
                        else ["recompute", "metadata"],
                    )
                    self.assertEqual(queue._num_published_destinations, 1)
                finally:
                    override.restore()

    def test_rebootstrap_waits_until_every_stage_closed_the_room(self):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._check_if_req_exceed_kv_capacity = Mock(return_value=False)
        queue.queue = []
        queue.pending_reqs = []
        queue.rebootstraps_waiting_close = []
        queue._create_receiver_and_enqueue = Mock()
        queue._init_receiver = Mock()
        queue.kv_manager = self.decode
        queue.gloo_group = object()
        self.decode.prefill_info_table = {
            "prefill:8998": SimpleNamespace(dp_size=1)
        }
        req = SimpleNamespace(
            bootstrap_room=1,
            bootstrap_host="prefill",
            bootstrap_port=8998,
            disagg_prefill_dp_rank=None,
        )
        closing = self.decode.closing_rooms
        closing.open(1, 2)
        closing.landed(1)
        # The other decode rank: a stage has not closed the room there yet.
        other_rank_holds = [True]

        def reduce_max(flags, group, op):
            return [int(flag or other_rank_holds[0]) for flag in flags]

        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=reduce_max,
        ):
            queue.add(req, is_rebootstrap=True)
            for _ in range(2):
                self.assertEqual(queue.rebootstraps_waiting_close, [req])
                queue._create_receiver_and_enqueue.assert_not_called()
                self.assertTrue(
                    self.decode.handle_room_closed([b"ROOM_CLOSED", b"1"])
                )
                queue._add_closed_rebootstraps()
            # Closed here, still held on the other rank: no rank enqueues it.
            self.assertFalse(closing.closing(1))
            self.assertEqual(queue.rebootstraps_waiting_close, [req])
            queue._create_receiver_and_enqueue.assert_not_called()
            other_rank_holds[0] = False
            queue._add_closed_rebootstraps()
            queue._add_closed_rebootstraps()
        queue._create_receiver_and_enqueue.assert_called_once_with(
            req, is_rebootstrap=True
        )
        queue._init_receiver.assert_called_once_with(
            queue._create_receiver_and_enqueue.return_value, 0
        )
        self.assertEqual(queue.rebootstraps_waiting_close, [])
        # A rank that never closes (it died) holds the room only until the
        # timeout counted from the landed KV.
        closing.open(2, 1)
        closing.landed(2)
        self.assertTrue(closing.closing(2))
        with patch(
            "sglang.srt.disaggregation.common.bootstrap.time.monotonic",
            return_value=float("inf"),
        ):
            self.assertFalse(closing.closing(2))
        self.assertNotIn(2, closing.rooms)

    def test_normal_bootstrap_keeps_room_without_dispatching_recompute(self):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._check_if_req_exceed_kv_capacity = Mock(return_value=False)
        queue.pending_reqs = []
        req = SimpleNamespace(
            bootstrap_room=7,
            bootstrap_host="prefill",
            bootstrap_port=8998,
            disagg_prefill_dp_rank=None,
            to_finish=None,
            finished_reason=None,
        )
        receiver = Mock(conclude_state=None)
        entry = DecodeRequest(req=req, kv_receiver=receiver)
        queue._create_receiver_and_enqueue = Mock(return_value=entry)
        queue.kv_manager = SimpleNamespace(
            prefill_info_table={
                "prefill:8998": SimpleNamespace(dp_size=1),
            },
            submit_prefill_recompute=Mock(),
        )
        queue.add(req)
        self.assertEqual(req.bootstrap_room, 7)
        receiver.init.assert_called_once_with(0)
        queue.kv_manager.submit_prefill_recompute.assert_not_called()
        self.assertFalse(entry.waiting_for_input)

    def test_rebootstrap_keeps_room_and_prefill_rank(self):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._check_if_req_exceed_kv_capacity = Mock(return_value=False)
        queue.queue = []
        queue.pending_reqs = []
        queue._create_receiver_and_enqueue = Mock()
        queue._init_receiver = Mock()
        req = SimpleNamespace(
            bootstrap_room=1,
            bootstrap_host="prefill",
            bootstrap_port=8998,
            disagg_prefill_dp_rank=3,
        )
        queue.kv_manager = SimpleNamespace(
            prefill_info_table={"prefill:8998": SimpleNamespace(dp_size=4)},
            closing_rooms=None,
        )
        queue.add(req, is_rebootstrap=True)
        self.assertEqual(req.bootstrap_room, 1)
        queue._init_receiver.assert_called_once_with(
            queue._create_receiver_and_enqueue.return_value, 3
        )
        queue.add(req, is_rebootstrap=True)
        self.assertEqual(req.bootstrap_room, 1)
        self.assertEqual(req.disagg_prefill_dp_rank, 3)


class TestPipelinedPrefillAttentionTPDecode(CustomTestCase):
    """PP prefill stages to decode attention TP / DCP ranks (K3.1, scaled down)."""

    STAGES = 3
    RANKS = 4

    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="prefill_complete"
        )
        override.install()
        self.addCleanup(override.restore)
        self.wire = deque()
        self.stages = []
        for stage in range(self.STAGES):
            mgr = TestAllocationIntegration.manager(self, "prefill", 10 + stage)
            mgr.pp_rank, mgr.pp_size = stage, self.STAGES
            mgr._prefill_unique_rank = Mock(return_value=stage)
            self.stages.append(mgr)
        self.ranks = [
            TestAllocationIntegration.manager(self, "decode", 20 + rank)
            for rank in range(self.RANKS)
        ]

    def flush(self):
        delivered = []
        while self.wire:
            endpoint, msg = self.wire.popleft()
            port = int(endpoint.rsplit(":", 1)[1])
            if endpoint.startswith("tcp://prefill:"):
                self.stages[port - 10]._handle_bootstrap_message(msg)
                continue
            mgr = self.ranks[port - 20]
            if mgr.handle_room_closed(msg):
                delivered.append((port - 20, "closed"))
                continue
            room, status, rank, reason = mgr.parse_kv_status_message(msg)
            delivered.append((port - 20, status))
            mgr.apply_prefill_status(
                bootstrap_room=room,
                status=status,
                prefill_rank=rank,
                failure_reason=reason,
            )
        return sorted(delivered, key=lambda d: (d[0], str(d[1])))

    def senders(self, room=1):
        return [MooncakeKVSender(mgr, "prefill:8998", room) for mgr in self.stages]

    def receiver(self, rank, room=1):
        mgr = self.ranks[rank]
        receiver = MooncakeKVReceiver(mgr, "prefill:8998", room)
        receiver.bootstrap_infos = [
            {"rank_ip": "prefill", "rank_port": 10 + stage}
            for stage in range(self.STAGES)
        ]
        mgr.prefill_info_table = {
            receiver.bootstrap_addr: PrefillServerInfo(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=self.STAGES,
                page_size=1,
                kv_cache_dtype=None,
                follow_bootstrap_room=True,
                decode_allocation_policy="prefill_complete",
                target_tp_rank=0,
                target_tp_ranks=[0],
                target_cp_ranks=[0],
                target_pp_ranks=list(range(self.STAGES)),
                required_dst_info_num=self.RANKS,
                required_prefill_response_num=self.STAGES,
            )
        }

        def connect(info):
            target = f"tcp://prefill:{info['rank_port']}"
            sock = SimpleNamespace(
                send_multipart=lambda msg: self.wire.append((target, msg))
            )
            return sock, threading.Lock()

        receiver._connect_to_bootstrap_server = connect
        with patch.object(receiver, "_setup_bootstrap_infos"):
            receiver.init(0)
        return receiver

    def ready(self, ranks):
        return [(rank, KVPoll.WaitingForInput) for rank in ranks]

    def targets(self):
        return [("decode", 20 + rank) for rank in range(self.RANKS)]

    def test_last_stage_readiness_reaches_every_decode_rank_once(self):
        senders = self.senders()
        receivers = [self.receiver(rank) for rank in range(self.RANKS - 1)]
        self.assertEqual(self.flush(), [])
        # Earlier stages finish first; every stage's KV exists only at the last.
        for sender in senders[:-1]:
            sender.mark_prefill_complete()
        self.assertEqual(self.flush(), [])
        self.assertEqual({r.poll() for r in receivers}, {KVPoll.Bootstrapping})
        senders[-1].mark_prefill_complete()
        self.assertEqual(self.flush(), self.ready(range(self.RANKS - 1)))
        # A decode rank that registers after completion hears readiness itself.
        receivers.append(self.receiver(self.RANKS - 1))
        self.assertEqual(self.flush(), self.ready([self.RANKS - 1]))
        self.assertEqual({r.poll() for r in receivers}, {KVPoll.WaitingForInput})
        # Prefill has no destinations until decode allocates and publishes them.
        self.assertEqual({s.poll() for s in senders}, {KVPoll.Bootstrapping})
        for mgr in self.stages:
            for rank in range(self.RANKS):
                port = str(20 + rank).encode()
                mgr._handle_bootstrap_message(
                    [b"BOOTSTRAP", b"1", b"decode", port, b"4"]
                )
        self.assertEqual(self.flush(), [])

    def test_ready_at_admit_notifies_once_from_first_stage(self):
        for mgr in self.stages:
            mgr.ready_at_admit = True
        senders = self.senders()
        receivers = [self.receiver(rank) for rank in range(self.RANKS - 1)]
        self.flush()
        # Every stage notes the admission; only PP0 tells decode to allocate.
        for sender in senders[1:]:
            sender.mark_admitted()
        self.assertEqual(self.flush(), [])
        senders[0].mark_admitted()
        self.assertEqual(self.flush(), self.ready(range(self.RANKS - 1)))
        # A second admission (void round) and the last stage's completion send nothing.
        senders[0].mark_admitted()
        for sender in senders:
            sender.mark_prefill_complete()
        self.assertEqual(self.flush(), [])
        # A decode rank that registers after admission hears readiness from PP0 alone.
        receivers.append(self.receiver(self.RANKS - 1))
        self.assertEqual(self.flush(), self.ready([self.RANKS - 1]))
        self.assertEqual({r.poll() for r in receivers}, {KVPoll.WaitingForInput})
        # Every stage's bootstrap timer starts at admission.
        self.assertTrue(all(s._prefill_complete_time is not None for s in senders))

    def test_admission_does_not_notify_without_ready_at_admit(self):
        senders = self.senders()
        [self.receiver(rank) for rank in range(self.RANKS)]
        self.flush()
        for sender in senders:
            sender.mark_admitted()
        self.assertEqual(self.flush(), [])
        self.assertTrue(all(s._prefill_complete_time is None for s in senders))

    def test_decode_headroom_reaches_each_prefill_first_stage_only(self):
        mgr = self.ranks[0]
        mgr.attn_tp_rank = mgr.attn_cp_rank = 0
        mgr.connection_lock = threading.Lock()
        mgr.connection_pool = {
            "p0": [
                {"rank_ip": "prefill", "rank_port": 10 + stage, "pp_rank": stage}
                for stage in range(self.STAGES)
            ],
            # A second prefill instance seen under two keys, and a dummy rank.
            "p1": [{"rank_ip": "prefill", "rank_port": 13, "pp_rank": 0}],
            "p1-dp": [
                {"rank_ip": "prefill", "rank_port": 13, "pp_rank": 0},
                {"rank_ip": "prefill", "rank_port": 14, "pp_rank": 0, "is_dummy": True},
            ],
        }
        sent = []

        def connect(info, fail=False):
            def send_multipart(msg, flags=0):
                if fail:
                    raise zmq.Again()
                sent.append((info["rank_port"], msg, flags))

            return SimpleNamespace(send_multipart=send_multipart), threading.Lock()

        with patch.object(
            CommonKVReceiver, "_connect_to_bootstrap_server", side_effect=connect
        ):
            self.assertTrue(mgr.publish_decode_headroom(1001, 5))
        # Split over the two prefill instances (slots rounded up); the send never waits.
        self.assertEqual(sorted(port for port, _, _ in sent), [10, 13])
        self.assertEqual({flags for _, _, flags in sent}, {zmq.NOBLOCK})
        msg = next(m for port, m, _ in sent if port == 10)
        self.assertEqual(msg, [b"HEADROOM", b"decode:20", b"500", b"1", b"3"])
        # The first stage keeps the latest report per decode DP.
        for mgr_stage in self.stages:
            mgr_stage.decode_headroom = {}
        self.stages[0]._handle_bootstrap_message(msg)
        self.stages[0]._handle_bootstrap_message(
            [b"HEADROOM", b"decode:20", b"40", b"2", b"0"]
        )
        self.assertEqual(self.stages[0].decode_headroom, {b"decode:20": (2, 40, 0)})
        # A full socket drops the report, and the caller learns it must resend.
        with patch.object(
            CommonKVReceiver,
            "_connect_to_bootstrap_server",
            side_effect=lambda info: connect(info, fail=True),
        ):
            self.assertFalse(mgr.publish_decode_headroom(1001, 5))
        # Only each decode DP's first rank reports.
        mgr.attn_cp_rank = 1
        with patch.object(CommonKVReceiver, "_connect_to_bootstrap_server") as conn:
            self.assertTrue(mgr.publish_decode_headroom(1001, 5))
        conn.assert_not_called()

    def landed(self, room=1):
        senders = self.senders(room)
        receivers = [self.receiver(rank, room) for rank in range(self.RANKS)]
        self.flush()
        senders[-1].mark_prefill_complete()
        self.flush()
        for mgr in self.stages:
            mgr.conclude_transfer(
                bootstrap_room=room, status=KVPoll.Success, targets=self.targets()
            )
        self.flush()
        return senders, receivers

    def test_each_stage_reports_success_at_its_transfer_end(self):
        senders = self.senders()
        receivers = [self.receiver(rank) for rank in range(self.RANKS)]
        self.flush()
        senders[-1].mark_prefill_complete()
        self.flush()
        # No stage has reached its release consensus (no clear()): each stage's
        # transfer end alone tells every decode rank its KV landed.
        for stage, mgr in enumerate(self.stages):
            mgr.conclude_transfer(
                bootstrap_room=1, status=KVPoll.Success, targets=self.targets()
            )
            self.assertEqual(
                self.flush(), [(rank, KVPoll.Success) for rank in range(self.RANKS)]
            )
            last = stage == self.STAGES - 1
            self.assertEqual(
                {r.poll() for r in receivers},
                {KVPoll.Success if last else KVPoll.WaitingForInput},
            )
        for receiver in receivers:
            receiver.clear()
        for stage, sender in enumerate(senders):
            self.assertTrue(all(m.closing_rooms.closing(1) for m in self.ranks))
            sender.clear()
            self.assertEqual(
                self.flush(), [(rank, "closed") for rank in range(self.RANKS)]
            )
        self.assertFalse(any(m.closing_rooms.closing(1) for m in self.ranks))
        for mgr in self.stages:
            self.assertNotIn(1, mgr.deferred_bootstrap.rooms)

    def test_late_close_never_reports_success_to_a_later_transfer(self):
        senders, receivers = self.landed()
        for receiver in receivers:
            self.assertEqual(receiver.poll(), KVPoll.Success)
            receiver.clear()
        # A later transfer of the room registers before the old stages close.
        later = [self.receiver(rank) for rank in range(self.RANKS)]
        self.flush()
        for sender in senders:
            sender.clear()
        self.assertEqual(
            self.flush(),
            sorted([(rank, "closed") for rank in range(self.RANKS)] * self.STAGES),
        )
        self.assertEqual({r.poll() for r in later}, {KVPoll.Bootstrapping})
        self.assertTrue(
            all(1 not in m.prefill_response_tracker.get(1, set()) for m in self.ranks)
        )

    def test_failure_after_landed_success_ends_as_under_early(self):
        # A stage fails the room after its KV landed (e.g. the decode peer's
        # heartbeat): decode keeps the request it already took, as under early;
        # a failure before the last stage landed fails every decode rank.
        for after_landed in (True, False):
            with self.subTest(after_landed=after_landed):
                self.wire.clear()
                for mgr in self.stages + self.ranks:
                    mgr.request_status.clear()
                    mgr.failure_records.clear()
                    if mgr.deferred_bootstrap is not None:
                        mgr.deferred_bootstrap.rooms.clear()
                senders = self.senders()
                receivers = [self.receiver(rank) for rank in range(self.RANKS)]
                self.flush()
                senders[-1].mark_prefill_complete()
                self.flush()
                stages = self.stages if after_landed else self.stages[:-1]
                for mgr in stages:
                    mgr.conclude_transfer(
                        bootstrap_room=1, status=KVPoll.Success, targets=self.targets()
                    )
                self.flush()
                expected = KVPoll.Success if after_landed else KVPoll.Failed
                if after_landed:
                    self.assertEqual({r.poll() for r in receivers}, {expected})
                    for receiver in receivers:
                        receiver.clear()
                self.stages[0].update_status(1, KVPoll.Failed)
                self.flush()
                for sender in senders:
                    sender.clear()
                self.flush()
                self.assertEqual({r.poll() for r in receivers}, {expected})
                if after_landed:
                    for mgr in self.ranks:
                        self.assertNotIn(1, mgr.request_status)
                        self.assertNotIn(1, mgr.failure_records)

    def test_any_stage_failure_fails_every_decode_rank(self):
        for failed_stage in range(self.STAGES):
            with self.subTest(failed_stage=failed_stage):
                self.wire.clear()
                for mgr in self.stages + self.ranks:
                    mgr.request_status.clear()
                    mgr.failure_records.clear()
                    if mgr.deferred_bootstrap is not None:
                        mgr.deferred_bootstrap.rooms.clear()
                senders = self.senders()
                receivers = [self.receiver(rank) for rank in range(self.RANKS)]
                self.flush()
                senders[-1].mark_prefill_complete()
                self.flush()
                self.stages[failed_stage].update_status(1, KVPoll.Failed)
                self.assertEqual(
                    self.flush(),
                    [(rank, KVPoll.Failed) for rank in range(self.RANKS)],
                )
                self.assertEqual({r.poll() for r in receivers}, {KVPoll.Failed})

    def test_pipelined_chunk_never_polls_its_stage_alone(self):
        sender = self.senders()[1]
        self.stages[1].update_status(1, KVPoll.Failed)
        req = SimpleNamespace(pending_bootstrap=True, disagg_kv_sender=sender)
        scheduler = SimpleNamespace(attn_cp_cpu_group=None, attn_tp_cpu_group=None)
        with patch(
            "sglang.srt.disaggregation.prefill.get_parallel",
            return_value=SimpleNamespace(pp_size=self.STAGES),
        ), patch(
            "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group"
        ) as poll:
            self.assertFalse(
                SchedulerDisaggregationPrefillMixin.check_bootstrap(scheduler, req)
            )
        poll.assert_not_called()
        self.assertTrue(req.pending_bootstrap)

    def _parked_stage(self, rid="parked", **fields):
        req = SimpleNamespace(
            rid=rid,
            pending_bootstrap=True,
            disagg_kv_sender=Mock(),
            wd_pending=False,
            **fields,
        )
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler.scheduler_stage_metrics = None
        scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = None
        scheduler.disagg_prefill_inflight_queue = [req]
        scheduler.output_streamer = Mock()
        scheduler.checkpoint_disagg_prefill = Mock()
        scheduler.send_kv_chunk = Mock()
        scheduler.tree_cache = MagicMock()
        scheduler._pp_pd_send_on_arrival = True

        def finalize(r):
            r.pending_bootstrap = False
            return True

        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            bind_destinations=Mock(return_value=True),
            finalize_bootstrap=Mock(side_effect=finalize),
        )
        return scheduler, req

    def _arrive(self, scheduler, polls):
        with patch(
            "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
            return_value=polls,
        ) as poll:
            scheduler.send_parked_on_arrival()
        return poll

    def test_stage_sends_parked_request_on_its_own_destinations(self):
        # Stage k's destinations arrived; the consensus still says Bootstrapping.
        scheduler, ready = self._parked_stage("ready")
        waiting = SimpleNamespace(
            rid="waiting", pending_bootstrap=True, disagg_kv_sender=Mock(), wd_pending=False
        )
        scheduler.disagg_prefill_inflight_queue = [ready, waiting]
        poll = self._arrive(scheduler, [KVPoll.WaitingForInput, KVPoll.Bootstrapping])
        # Only parked requests are polled, and the poll agrees across TP/CP ranks.
        self.assertEqual(
            poll.call_args.args[0],
            [ready.disagg_kv_sender, waiting.disagg_kv_sender],
        )
        scheduler.send_kv_chunk.assert_called_once_with(ready, last_chunk=True)
        queue = scheduler.disagg_prefill_bootstrap_queue
        queue.bind_destinations.assert_called_once_with(ready)
        # Transport only: bootstrap stays pending until the consensus, on every stage.
        queue.finalize_bootstrap.assert_not_called()
        self.assertTrue(ready.pending_bootstrap)
        self.assertTrue(ready.disagg_sent_on_arrival)
        scheduler.checkpoint_disagg_prefill.assert_not_called()
        # A request sent here is not polled again.
        poll = self._arrive(scheduler, [KVPoll.Bootstrapping])
        self.assertEqual(poll.call_args.args[0], [waiting.disagg_kv_sender])
        # Sent here, Bootstrapping at the consensus: it stays in flight, not an error.
        with patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache") as ckpt:
            scheduler.process_disagg_prefill_inflight_queue(
                pp_consensus_polls=[KVPoll.Bootstrapping] * 2
            )
        ckpt.assert_not_called()
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [ready, waiting])
        scheduler.send_kv_chunk.assert_called_once_with(ready, last_chunk=True)

    def test_every_stage_inserts_parked_request_at_the_consensus(self):
        # Stage 0 got decode's destinations a beat early and sent; stage 1 did not.
        # Both conclude bootstrap and insert at the same consensus beat, frees held.
        def stage(arrived):
            scheduler, req = self._parked_stage()
            self._arrive(
                scheduler,
                [KVPoll.WaitingForInput if arrived else KVPoll.Bootstrapping],
            )
            # The send left every flag the stages decide on as it was.
            self.assertTrue(req.pending_bootstrap)
            return scheduler, req

        # A failure before the consensus ends the request alike on both stages.
        for scheduler, req in [stage(arrived=True), stage(arrived=False)]:
            scheduler.handle_bootstrap_failure = Mock()
            with patch(
                "sglang.srt.disaggregation.prefill.checkpoint_kv_cache"
            ) as ckpt:
                scheduler.process_disagg_prefill_inflight_queue(
                    pp_consensus_polls=[KVPoll.Failed]
                )
            ckpt.assert_not_called()
            scheduler.handle_bootstrap_failure.assert_called_once_with(req)
            self.assertEqual(scheduler.disagg_prefill_inflight_queue, [])

        # The consensus may first show the request past WaitingForInput: every
        # stage sent on arrival before PP0 polled. It concludes the same way.
        for first_seen in (KVPoll.WaitingForInput, KVPoll.Transferring):
            stages = [stage(arrived=True), stage(arrived=False)]
            if first_seen == KVPoll.Transferring:
                stages = stages[:1]
            for scheduler, req in stages:
                with patch(
                    "sglang.srt.disaggregation.prefill.checkpoint_kv_cache"
                ) as ckpt:
                    scheduler.process_disagg_prefill_inflight_queue(
                        pp_consensus_polls=[KVPoll.Bootstrapping]
                    )
                    ckpt.assert_not_called()
                    self.assertTrue(req.pending_bootstrap)
                    scheduler.process_disagg_prefill_inflight_queue(
                        pp_consensus_polls=[first_seen]
                    )
                    ckpt.assert_called_once_with(req, scheduler.tree_cache)
                self.assertFalse(req.pending_bootstrap)
                scheduler.tree_cache.defer_device_frees.assert_called_once()
                scheduler.checkpoint_disagg_prefill.assert_not_called()
                # One last-chunk send per stage: on arrival, or at the consensus.
                scheduler.send_kv_chunk.assert_called_once_with(req, last_chunk=True)
                self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_wd_checkpoint"),
        "this tree has no external load verdict (WDPL)",
    )
    def test_load_verdict_holds_frees_alike_on_every_stage(self):
        # The verdict lands between two stages' arrivals: one has sent, one has not.
        # Both insert with the dedup frees held until the release (v3 freed them
        # at once on the stage that had not sent, and the pool sizes split).
        for arrived in (True, False):
            with self.subTest(arrived=arrived):
                scheduler, req = self._parked_stage(
                    disagg_deferred_frees=None, wd_checkpoint_due=True
                )
                req.wd_pending = True
                self._arrive(
                    scheduler,
                    [KVPoll.WaitingForInput if arrived else KVPoll.Bootstrapping],
                )
                with patch(
                    "sglang.srt.disaggregation.prefill.checkpoint_kv_cache"
                ) as ckpt:
                    scheduler._wd_checkpoint(req)
                ckpt.assert_called_once_with(req, scheduler.tree_cache)
                scheduler.tree_cache.defer_device_frees.assert_called_once()
                scheduler.checkpoint_disagg_prefill.assert_not_called()
        # Without a send on arrival nothing reads a pending request's pages: as before.
        scheduler, req = self._parked_stage()
        scheduler._pp_pd_send_on_arrival = False
        scheduler._wd_checkpoint(req)
        scheduler.checkpoint_disagg_prefill.assert_called_once_with(req)
        scheduler.tree_cache.defer_device_frees.assert_not_called()

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_wd_apply"),
        "this tree has no external load verdict (WDPL)",
    )
    def test_load_verdict_voids_only_the_request_whose_kv_did_not_land(self):
        # A post-read check fails one of a batch's two loads on rank 0; rank 1's both
        # landed. Both ranks void only that request; the other one is kept (it was
        # voided too, and its room failed at the 300 s transfer timeout).
        def finish(landed, peer):
            def all_reduce(tensor, op):
                tensor.copy_(torch.minimum(tensor, peer.pop(0)))

            cache_linker = SimpleNamespace(
                finish_layer_wise_loading=Mock(return_value=landed),
                failed_load_rids=Mock(return_value=set() if landed else {"b"}),
            )
            linker = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
            linker.cache = SimpleNamespace(_all_reduce_attn_groups=all_reduce)
            linker.cache_linker = cache_linker
            linker.inflight_load_rids, linker.inflight_load_index = ["a", "b"], 3
            linker.private_load_indices = {}
            tree_cache = SimpleNamespace(
                linker=linker, load_void_recompute=True, _held_failed_loads=0
            )
            reqs = [
                SimpleNamespace(
                    rid=rid,
                    kv=SimpleNamespace(holds_kv=True),
                    wd_void=False,
                    wd_taint=False,
                    wd_hold_sends=False,
                    wd_checkpoint_due=False,
                )
                for rid in "ab"
            ]
            failed = UnifiedRadixCache.finish_external_linker_loads(tree_cache, reqs)
            self.assertEqual([req.rid for req in failed], ["b"])
            calls = cache_linker.failed_load_rids.call_args_list
            self.assertEqual(calls, [] if landed else [((3,),)])
            return tree_cache, reqs, failed

        finish(True, [torch.tensor([0]), torch.tensor([1, 0])])
        tree_cache, reqs, _ = finish(False, [torch.tensor([1]), torch.tensor([1, 1])])
        # The PP loop's void recompute: the same verdict, taken at the batch's result.
        tree_cache.linker.inflight_load_rids = ["a", "b"]
        tree_cache.linker.inflight_load_index = 3
        tree_cache.linker.cache.peer = [torch.tensor([1]), torch.tensor([1, 1])]
        tree_cache.linker.cache._all_reduce_attn_groups = lambda tensor, op: tensor.copy_(
            torch.minimum(tensor, tree_cache.linker.cache.peer.pop(0))
        )
        scheduler = self._wd_stage(tree_cache.linker, first=True, last=True)
        scheduler._wd_on_launch(SimpleNamespace(reqs=reqs, forward_iter=7))
        scheduler._wd_judge(7)
        scheduler._wd_apply(*scheduler._wd_relay_word())
        self.assertEqual(scheduler._wd_voided, [reqs[1]])
        self.assertTrue(reqs[1].wd_void and reqs[1].wd_hold_sends)
        self.assertFalse(reqs[0].wd_pending or reqs[0].wd_void or reqs[0].wd_hold_sends)
        self.assertEqual(scheduler._wd_stats["void_unloaded"], 0)

    class _WdStore(dict):
        def collect(self, key):
            return [self.get(key)]

    def _wd_stage(self, linker, first, last, tp_size=1):
        """A PP PD prefill stage after _wd_init, over ``linker`` (a UnifiedCacheLinkerWrapper)."""
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler.tree_cache = SimpleNamespace(
            linker=linker, use_void_recompute=Mock(), _held_failed_loads=0
        )
        scheduler.enable_unified_cache_external_linker = True
        scheduler.enable_staging = False
        scheduler.pp_group = SimpleNamespace(is_first_rank=first, is_last_rank=last)
        store = self._WdStore()
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_manager=SimpleNamespace(request_status=store)
        )
        prefill = "sglang.srt.disaggregation.prefill"
        with (
            envs.SGLANG_ENABLE_EXTERNAL_LOAD_QUARANTINE.override(True),
            patch(f"{prefill}.PPConsensusStore", self._WdStore),
            patch(
                f"{prefill}.get_disagg",
                lambda: SimpleNamespace(disaggregation_transfer_backend="mooncake"),
            ),
            patch(f"{prefill}.get_parallel", lambda: SimpleNamespace(tp_size=tp_size)),
        ):
            scheduler._wd_init(release_relay=True)
        self.assertTrue(scheduler._wd_on)
        return scheduler

    @staticmethod
    def _wd_linker(ready=False, landed=True, failed=()):
        """A wrapper over a linker whose loads land (or ``failed`` do not); ``ready``: its
        verdict is final before the batch's result."""
        linker = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
        linker.cache = SimpleNamespace(_all_reduce_attn_groups=lambda tensor, op: None)
        linker.cache_linker = SimpleNamespace(
            finish_layer_wise_loading=Mock(return_value=landed),
            failed_load_rids=Mock(return_value=set(failed)),
            load_verdict_ready=Mock(return_value=ready),
        )
        linker.inflight_load_rids, linker.inflight_load_index = [], -1
        linker.private_load_indices, linker.last_load_rids = {}, frozenset()
        return linker

    @staticmethod
    def _wd_req(rid, **fields):
        return SimpleNamespace(
            rid=rid, kv=SimpleNamespace(holds_kv=True), wd_void=False, wd_taint=False,
            wd_hold_sends=False, wd_checkpoint_due=False, wd_pending=False,
            wd_unjudged=False, **fields,
        )

    def _wd_launch(self, scheduler, rids, loaded, forward_iter):
        linker = scheduler.tree_cache.linker
        reqs = [self._wd_req(rid) for rid in rids]
        linker.inflight_load_rids = list(loaded)
        linker.inflight_load_index = forward_iter
        scheduler._wd_on_launch(SimpleNamespace(reqs=reqs, forward_iter=forward_iter))
        return reqs

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_wd_judge"),
        "this tree takes the load verdict at the launch (before WP-A3)",
    )
    def test_load_verdict_is_taken_once_the_forward_passed_its_waits_not_at_the_launch(self):
        # A read slower than the host launch: nothing is judged at the launch (8249a41
        # cancelled such a batch there and its requests computed again); the request
        # sends nothing of the round, early or middle chunk, until the verdict, which
        # comes as soon as the linker's is final, or at the batch's result.
        linker = self._wd_linker(ready=False)
        scheduler = self._wd_stage(linker, first=True, last=False)
        a, c = self._wd_launch(scheduler, ["a", "c"], ["a"], forward_iter=7)
        linker.cache_linker.finish_layer_wise_loading.assert_not_called()
        self.assertTrue(a.wd_unjudged and a.wd_pending)
        self.assertFalse(c.wd_unjudged or c.wd_pending)
        self.assertEqual(linker.last_load_rids, frozenset({"a"}))
        event = Mock()
        event.query.return_value = True
        scheduler.disagg_prefill_early_send_pending = deque(
            [(7, event, None, [(0, a)]), (8, event, None, [(1, c)])]
        )
        scheduler.disagg_prefill_early_sent_rids = set()
        scheduler.disagg_prefill_early_send_stats = {"early": 0, "deferred": 0}
        sent = []
        scheduler._send_kv_chunk = lambda req, **kw: sent.append(req.rid)
        scheduler._pp_pd_flush_early_sends()
        self.assertEqual((sent, len(scheduler._wd_open)), ([], 1))
        # A middle chunk of a request not judged waits too (a later send covers it).
        sender = Mock()
        a.disagg_kv_sender = sender
        SchedulerDisaggregationPrefillMixin._send_kv_chunk(scheduler, a, last_chunk=False)
        sender.send.assert_not_called()
        # Its reads ended (the forward has not reached its result yet): judged now.
        linker.cache_linker.load_verdict_ready.return_value = True
        scheduler._pp_pd_flush_early_sends()
        self.assertEqual(sent, ["a", "c"])
        self.assertFalse(a.wd_unjudged or a.wd_hold_sends)
        self.assertEqual(scheduler._wd_stats["judged_early"], 1)
        self.assertEqual(scheduler._wd_out, [(0, [])])
        linker.cache_linker.finish_layer_wise_loading.assert_called_once_with(7)
        # The result judges what is still open, ready or not.
        linker.cache_linker.load_verdict_ready.return_value = False
        b, d = self._wd_launch(scheduler, ["b", "d"], ["b", "d"], forward_iter=9)
        scheduler._wd_judge()
        self.assertTrue(b.wd_unjudged)
        scheduler._wd_judge(9)
        self.assertFalse(b.wd_unjudged or d.wd_unjudged)
        self.assertEqual(scheduler._wd_out, [(0, []), (1, [])])
        self.assertEqual(scheduler._wd_stats["judged_early"], 1)
        # Without SGLANG_PP_PD_EARLY_SEND_WHEN_READY a last chunk goes to the transfer
        # worker at its launch; one whose load is not judged here goes to the flush.
        scheduler.chunked_req = None
        scheduler._pp_early_send_hold_loaded = False
        scheduler._pp_early_send_when_ready = False
        late = self._admit_req(
            "late", extend_end=4, origin_input_ids=[0] * 4, metadata_buffer_index=0,
            discard_output_reason=None, return_logprob=False, return_sampling_mask=False,
            grammar=None, bootstrap_host="decode", pending_bootstrap=False,
            disagg_kv_sender=SimpleNamespace(supports_host_tensor_indices=True),
            wd_unjudged=True,
        )
        scheduler._pp_pd_early_send_last_chunks(
            SimpleNamespace(reqs=[late], forward_iter=11), None, event
        )
        self.assertEqual(sent, ["a", "c"])
        self.assertEqual(
            list(scheduler.disagg_prefill_early_send_pending), [(11, event, None, [(0, late)])]
        )

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_wd_judge"),
        "this tree takes the load verdict at the launch (before WP-A3)",
    )
    def test_a_stage_judges_a_load_with_its_upstreams_verdict_and_relays_its_own(self):
        # A stage after a failed one computed on bad input: it judges a batch only with
        # the stage before's verdict, relayed with the requests, and relays the union.
        linker = self._wd_linker(ready=True, landed=False, failed={"a"})
        scheduler = self._wd_stage(linker, first=False, last=False)
        a, b, c = self._wd_launch(scheduler, ["a", "b", "c"], ["a", "b", "c"], 4)
        scheduler._wd_judge()
        self.assertTrue(a.wd_unjudged and b.wd_unjudged)
        upstream = PPLoadVerdictReq(verdicts=[(0, [1])])
        upstream = pickle.loads(pickle.dumps(upstream))  # (the request relay pickles it)
        scheduler.handle_pp_load_verdict(upstream)
        scheduler._wd_judge()
        self.assertEqual(
            [(r.wd_unjudged, r.wd_taint, r.wd_hold_sends) for r in (a, b, c)],
            [(False, True, True), (False, True, True), (False, False, False)],
        )
        other = SimpleNamespace(rid="queued")
        out = scheduler._wd_relay_out([upstream, other])
        self.assertEqual(out[0], other)
        self.assertEqual(out[1].verdicts, [(0, [0, 1])])
        self.assertEqual((scheduler._wd_out, scheduler._wd_up), ([], {}))
        self.assertEqual(scheduler._wd_relay_out([other]), [other])
        # At its result a batch has the stage before's verdict (it judged it in this
        # pass at the latest); if not, the batch is void rather than guessed.
        d, = self._wd_launch(scheduler, ["d"], ["d"], 5)
        scheduler._wd_judge(5)
        self.assertTrue(d.wd_taint and not d.wd_unjudged)
        self.assertEqual(scheduler._wd_stats["upstream_missing"], 1)
        # A verdict reduced across TP ranks is taken at the result only.
        scheduler = self._wd_stage(self._wd_linker(ready=True), first=True, last=True, tp_size=2)
        e, = self._wd_launch(scheduler, ["e"], ["e"], 6)
        scheduler._wd_judge()
        self.assertTrue(e.wd_unjudged)
        scheduler._wd_judge(6)
        self.assertFalse(e.wd_unjudged)
        self.assertEqual(scheduler._wd_store, {"wd:0": 1})

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_wd_judge"),
        "this tree takes the load verdict at the launch (before WP-A3)",
    )
    def test_every_stage_has_its_upstreams_verdict_by_its_result_in_any_order(self):
        # Three stages, the PP loop's order per pass n: ingest the request relay of the
        # stage before (its pass n), launch, early flush, the result of the batch
        # launched LOOP - 1 passes before (judged there at the latest), relay on. With
        # linker verdicts final early on some stages or none, and with the stages in
        # lockstep or each running all its passes ahead of the next (any order the relay
        # allows), every stage has its upstream's verdict at its result.
        stages, loop, batches = 3, 3, 6
        passes = range(batches + loop)
        orders = {
            "lockstep": [(n, k) for n in passes for k in range(stages)],
            "lead": [(n, k) for k in range(stages) for n in passes],
        }
        for (name, order), early in itertools.product(
            orders.items(), ((False,) * 3, (True, False, True), (False, True, True))
        ):
            with self.subTest(order=name, early=early):
                linkers = [
                    self._wd_linker(ready=r, landed=k != 1, failed={"r2"} if k == 1 else ())
                    for k, r in enumerate(early)
                ]
                sched = [
                    self._wd_stage(linkers[k], first=k == 0, last=k == stages - 1)
                    for k in range(stages)
                ]
                relay = [dict() for _ in range(stages)]  # stage k's relay by pass
                reqs = [[None] * batches for _ in range(stages)]
                for n, k in order:
                    got = relay[k - 1].pop(n, []) if k else []
                    for r in got:
                        if isinstance(r, PPLoadVerdictReq):
                            sched[k].handle_pp_load_verdict(pickle.loads(pickle.dumps(r)))
                    if n < batches:
                        reqs[k][n] = self._wd_launch(sched[k], [f"r{n}"], [f"r{n}"], n)[0]
                    sched[k]._wd_judge()
                    done = n - loop + 1
                    if 0 <= done < batches:
                        sched[k]._wd_judge(done)
                        self.assertFalse(reqs[k][done].wd_unjudged)
                    if k < stages - 1:
                        relay[k][n] = sched[k]._wd_relay_out(got)
                for k in range(stages):
                    self.assertEqual(sched[k]._wd_stats["upstream_missing"], 0)
                    self.assertEqual(
                        [r.wd_taint for r in reqs[k]], [k >= 1 and i == 2 for i in range(batches)]
                    )
                store = sched[-1]._wd_store
                self.assertEqual(
                    [store[f"wd:{s}"] for s in range(batches)], [1, 1, -1, 1, 1, 1]
                )

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_wd_judge"),
        "this tree takes the load verdict at the launch (before WP-A3)",
    )
    def test_the_pp_loop_judges_a_result_after_its_sync_and_before_its_sends(self):
        # The PP prefill loop's order: run_batch only takes the loads it started; a
        # batch's result sync, then its loads' verdict, then that result's early sends
        # and its processing; the pass's verdicts leave with the request relay.
        from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin

        loop = inspect.getsource(SchedulerPPMixin.event_loop_pp_disagg_prefill)
        sync = loop.index("d2h_event.synchronize()")
        judge = loop.index("self._wd_judge(self.mbs[next_mb_id].forward_iter)")
        flush = loop.index("self._pp_pd_flush_early_sends(", sync)
        self.assertLess(sync, judge)
        self.assertLess(judge, flush)
        self.assertLess(flush, loop.index("self._pp_process_batch_result("))
        self.assertLess(
            loop.index("recv_reqs = self._wd_relay_out(recv_reqs)"),
            loop.index("self._pp_send_reqs_to_next_stage(recv_reqs)"),
        )
        run = inspect.getsource(Scheduler.run_batch)
        self.assertLess(run.index("if self._wd_on:"), run.index("self._wd_on_launch(batch)"))
        self.assertLess(
            run.index("self._wd_on_launch(batch)"),
            run.index("finish_external_linker_loads"),
        )
        self.assertIn(
            "(PPLoadVerdictReq, self.handle_pp_load_verdict)",
            inspect.getsource(Scheduler.init_request_dispatcher),
        )

    def _void_round_stage(self, sender, posted):
        req = SimpleNamespace(
            rid=f"r{sender.bootstrap_room}",
            bootstrap_room=sender.bootstrap_room,
            disagg_round=0,
            wd_posted=posted,
            wd_unjudged=False,
            wd_hold_sends=not posted,
            grammar=None,
            output_ids=[],
            return_logprob=False,
            disagg_kv_sender=sender,
            time_stats=MagicMock(),
            reset_for_retract=Mock(),
            advance_cache_request_handle=Mock(),
            cache_request_handle=None,
        )
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler.tree_cache = MagicMock()
        scheduler.waiting_queue = []
        scheduler.processed_tokens_counter = 0
        scheduler.disagg_prefill_early_sent_rids = set()
        scheduler.disagg_prefill_pending_chunk_rids = set()
        scheduler._wd_stats = {"requeued": 0}
        scheduler._apply_deferred_frees = Mock()
        return scheduler, req

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_wd_requeue"),
        "this tree has no external load verdict (WDPL)",
    )
    def test_void_round_transfer_timeout_counts_from_the_new_round(self):
        # Round 1's last chunk is at t=0 and the recompute ends at t=370. A stage that
        # posted its KV holds the new round's last chunk, a voided one sends it; on
        # both the 300 s timeout counts from t=370 (round 1's failed it at 375.3 s).
        mgr = self.stages[0]
        mgr.transfer_timeout, mgr.mamba_state_last = 300, False
        mgr.enable_all_cp_ranks_for_transfer = False
        mgr.add_transfer_request = Mock()
        clock = "sglang.srt.disaggregation.common.conn.time.perf_counter"
        for room, posted in ((1, True), (2, False)):
            with self.subTest(posted=posted):
                sender = MooncakeKVSender(mgr, "prefill:8998", room)
                sender.init(num_kv_indices=2)
                scheduler, req = self._void_round_stage(sender, posted)
                with patch(clock, return_value=0.0):
                    if posted:
                        sender.send(np.arange(2, dtype=np.int32))
                    else:
                        scheduler._send_kv_chunk(req, last_chunk=True)
                with patch("sglang.srt.disaggregation.prefill.release_kv_cache"):
                    scheduler._wd_requeue(req)
                with patch(clock, return_value=370.0):
                    if posted:
                        scheduler._send_kv_chunk(req, last_chunk=True)
                    else:
                        sender.send(np.arange(2, dtype=np.int32))
                with patch.object(mgr, "fail_room_on_timeout") as fail:
                    with patch(clock, return_value=375.3):
                        self.assertIsNone(
                            sender._check_transfer_timeout(
                                KVPoll.WaitingForInput, mgr.check_status
                            )
                        )
                    fail.assert_not_called()
                    with patch(clock, return_value=670.5):
                        self.assertEqual(
                            sender._check_transfer_timeout(
                                KVPoll.WaitingForInput, mgr.check_status
                            ),
                            KVPoll.Failed,
                        )
                    fail.assert_called_once()

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_wd_requeue"),
        "this tree has no external load verdict (WDPL)",
    )
    def test_void_round_of_a_fake_sender_request_requeues_and_holds(self):
        # A fake-bootstrap request pairs FakeKVSender (no round clock) with the
        # backend's manager; its void round and held last chunk must not raise.
        mgr = self.stages[0]
        mgr.mamba_state_last = False
        sender = FakeKVSender(mgr, "fake", 3)
        scheduler, req = self._void_round_stage(sender, posted=True)
        with patch("sglang.srt.disaggregation.prefill.release_kv_cache"):
            scheduler._wd_requeue(req)
        scheduler._send_kv_chunk(req, last_chunk=True)
        self.assertEqual(scheduler.waiting_queue, [req])
        self.assertTrue(req.wd_hold_sends)
        self.assertFalse(sender.has_sent)

    def test_destinations_bind_once_and_bootstrap_concludes_at_finalize(self):
        from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue

        sender = Mock()
        sender.pop_decode_prefix_len.return_value = 4
        req = SimpleNamespace(
            pending_bootstrap=True,
            disagg_kv_sender=sender,
            metadata_buffer_index=7,
            time_stats=Mock(),
        )
        queue = SimpleNamespace(
            ensure_metadata_buffer=lambda r: True,
            _num_pages_to_send=lambda r, prefix: 3,
        )
        queue.bind_destinations = MethodType(PrefillBootstrapQueue.bind_destinations, queue)
        self.assertTrue(queue.bind_destinations(req))
        self.assertTrue(req.pending_bootstrap)
        self.assertEqual((req.start_send_idx, req.disagg_decode_prefix_len), (4, 4))
        self.assertTrue(PrefillBootstrapQueue.finalize_bootstrap(queue, req))
        self.assertFalse(req.pending_bootstrap)
        sender.pop_decode_prefix_len.assert_called_once()
        sender.init.assert_called_once_with(3, 7)

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_log_admit_stats"),
        "this tree has no park-wait histogram (P overlay)",
    )
    def test_parked_request_records_its_wait_for_destinations_once(self):
        from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue

        queue = SimpleNamespace(
            ensure_metadata_buffer=lambda r: True,
            _num_pages_to_send=lambda r, prefix: 3,
            park_waits=[0] * 6,
            park_wait_sum=0.0,
        )
        queue.bind_destinations = MethodType(PrefillBootstrapQueue.bind_destinations, queue)
        parked = SimpleNamespace(
            pending_bootstrap=True,
            disagg_kv_sender=Mock(),
            metadata_buffer_index=8,
            time_stats=Mock(),
            disagg_parked_at=time.perf_counter() - 2,
        )
        self.assertTrue(queue.bind_destinations(parked))
        self.assertTrue(queue.bind_destinations(parked))
        self.assertEqual(queue.park_waits, [0, 0, 0, 1, 0, 0])
        self.assertGreaterEqual(queue.park_wait_sum, 2)

    def test_relayed_consensus_sends_parked_request_without_placeholder_aux(self):
        for placeholder in (True, False):
            with self.subTest(placeholder=placeholder):
                req = SimpleNamespace(
                    rid="parked",
                    disagg_kv_sender=Mock(),
                    pending_bootstrap=True,
                    disagg_aux_placeholder=placeholder,
                    wd_pending=False,
                )
                scheduler = SchedulerDisaggregationPrefillMixin()
                scheduler.scheduler_stage_metrics = None
                scheduler.disagg_prefill_inflight_queue = [req]
                scheduler.output_streamer = Mock()
                scheduler.checkpoint_disagg_prefill = Mock()
                scheduler._pp_pd_local_placeholder = False
                scheduler.kv_checksum_computer = None
                scheduler._send_kv_chunk = Mock()

                def finalize(r):
                    r.pending_bootstrap = False
                    return True

                scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
                    finalize_bootstrap=Mock(side_effect=finalize)
                )
                scheduler.process_disagg_prefill_inflight_queue(
                    pp_consensus_polls=[KVPoll.Bootstrapping]
                )
                scheduler._send_kv_chunk.assert_not_called()
                scheduler.process_disagg_prefill_inflight_queue(
                    pp_consensus_polls=[KVPoll.WaitingForInput]
                )
                scheduler._send_kv_chunk.assert_called_once_with(
                    req, last_chunk=True, end_idx=None, send_aux=not placeholder
                )
                self.assertEqual(scheduler.disagg_prefill_inflight_queue, [req])

    def _admit_req(self, rid, **fields):
        base = dict(
            rid=rid,
            pending_bootstrap=True,
            disagg_kv_sender=Mock(),
            disagg_admit_noted=False,
            disagg_admit_stash=None,
            disagg_admit_resulted=False,
            disagg_headroom_counted=False,
            disagg_dst_dp=None,
            bootstrap_room=sum(rid.encode()),
            to_finish=None,
            finished_reason=None,
        )
        base.update(fields)
        return SimpleNamespace(**base)

    def _admit_queue(self, headroom=None):
        return SimpleNamespace(
            queue=[],
            admit_unbound=[],
            admit_inflight=[],
            park_waits=[0] * 6,
            park_wait_sum=0.0,
            kv_manager=SimpleNamespace(
                decode_headroom={} if headroom is None else headroom,
                decode_headroom_stamps={},
                deferred_bootstrap=DeferredBootstrap(8),
            ),
        )

    def _admit_stage(self, kv_manager=None, waiting=()):
        stage = SchedulerDisaggregationPrefillMixin()
        stage._pp_headroom_gate = True
        stage._pp_admit_replaying = False
        stage.disagg_prefill_bootstrap_queue = self._admit_queue()
        if kv_manager is not None:
            kv_manager.decode_headroom_stamps = {}
            stage.disagg_prefill_bootstrap_queue.kv_manager = kv_manager
        stage.waiting_queue = [self._admit_req(rid, **fields) for rid, fields in waiting]
        return stage

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_note_admitted"),
        "this tree has no ready-at-admit (P overlay)",
    )
    def test_replaying_stage_binds_but_does_not_retain_decode_credits(self):
        for replay in (False, True):
            with self.subTest(replay=replay):
                stage = self._admit_stage()
                stage._pp_admit_replaying = replay
                req = self._admit_req("new")
                batch = SimpleNamespace(reqs=[req])
                stage._pp_pd_note_admitted(batch)
                stage._pp_pd_note_admitted(batch)
                req.disagg_kv_sender.mark_admitted.assert_called_once_with()
                queue = stage.disagg_prefill_bootstrap_queue
                self.assertEqual(queue.admit_unbound, [req])
                self.assertEqual(queue.admit_inflight, [] if replay else [req])
                self.assertEqual(
                    queue.kv_manager.decode_headroom_stamps,
                    {} if replay else {req.bootstrap_room: {}},
                )

    def _admit_pass(self, stage):
        """The decode gate of get_new_batch_prefill's admission loop, over the waiting
        queue: the admitted rids and the credit each decode DP has left."""
        left = stage._pp_pd_decode_left()
        admitted = []
        for req in stage.waiting_queue:
            room = None
            if req.pending_bootstrap and not req.disagg_admit_noted:
                room = stage._pp_pd_decode_room(req, left)
                if room is None:
                    continue
            admitted.append(req.rid)
            if room is not None:
                room[0] -= len(req.origin_input_ids)
                room[1] -= 1
        return admitted, left

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_note_admitted"),
        "this tree has no ready-at-admit (P overlay)",
    )
    def test_admission_is_noted_once_for_the_relayed_binding(self):
        scheduler = SchedulerDisaggregationPrefillMixin()
        queue = self._admit_queue()
        scheduler.disagg_prefill_bootstrap_queue = queue
        new, bound = self._admit_req("new"), self._admit_req("bound")
        bound.pending_bootstrap = False
        batch = SimpleNamespace(reqs=[new, bound])
        scheduler._pp_pd_note_admitted(batch)
        # The next chunk of the same request is not a second admission.
        scheduler._pp_pd_note_admitted(batch)
        scheduler._pp_pd_note_admitted(None)
        self.assertEqual(queue.admit_unbound, [new])
        new.disagg_kv_sender.mark_admitted.assert_called_once_with()
        bound.disagg_kv_sender.mark_admitted.assert_not_called()

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_note_admitted"),
        "this tree has no ready-at-admit (P overlay)",
    )
    def test_admitted_requests_bind_at_the_relayed_poll_on_every_stage(self):
        from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue

        def stage(pp_rank):
            queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
            queue.queue = []
            queue.pp_rank, queue.pp_size = pp_rank, self.STAGES
            queue.pp_poll_sync_work_list = []
            queue.scheduler_stage_metrics = None
            queue.scheduler = SimpleNamespace(
                attn_cp_cpu_group=None, attn_tp_cpu_group=None, pp_group=None
            )
            queue.bind_destinations = Mock(return_value=True)
            reqs = {
                rid: self._admit_req(rid)
                for rid in ("ready", "waiting", "resulted", "aborted")
            }
            reqs["resulted"].disagg_admit_resulted = True
            reqs["aborted"].finished_reason = FINISH_ABORT()
            queue.admit_unbound = list(reqs.values())
            queue.just_bound = []
            return queue, reqs

        # Each stage applies PP0's relayed polls, whatever its own senders say.
        for pp_rank in range(self.STAGES):
            queue, reqs = stage(pp_rank)
            with patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_prefill_pp",
                return_value=[KVPoll.WaitingForInput, KVPoll.Bootstrapping],
            ) as poll:
                self.assertEqual(queue.pop_bootstrapped(), [])
            # The parked path owns requests whose result came first, and ended ones.
            self.assertEqual(
                poll.call_args.args[0],
                [reqs["ready"].disagg_kv_sender, reqs["waiting"].disagg_kv_sender],
            )
            self.assertEqual(queue.just_bound, [reqs["ready"]])
            self.assertEqual(queue.admit_unbound, [reqs["waiting"]])
            self.assertFalse(reqs["ready"].pending_bootstrap)
            self.assertTrue(reqs["waiting"].pending_bootstrap)
            queue.bind_destinations.assert_called_once_with(reqs["ready"])
        # Nothing queued and nothing unbound: no relay round at all, on every stage.
        queue.admit_unbound, queue.just_bound = [], []
        with patch(
            "sglang.srt.disaggregation.prefill.poll_and_all_reduce_prefill_pp"
        ) as poll:
            self.assertEqual(queue.pop_bootstrapped(), [])
        poll.assert_not_called()

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_headroom_snapshot"),
        "this tree has no decode headroom gate (P overlay)",
    )
    def test_decode_headroom_credit_is_relayed_and_spent_alike_on_every_stage(self):
        from sglang.srt.managers.io_struct import DecodeHeadroomReq

        first = SchedulerDisaggregationPrefillMixin()
        first.waiting_queue = []
        headroom = {}
        first.disagg_prefill_bootstrap_queue = self._admit_queue(headroom)
        # No report yet: nothing relayed, and admission stays ungated.
        self.assertEqual(first._pp_pd_headroom_snapshot(), [])
        headroom[b"decode:20"] = (1, 300, 2)
        headroom[b"decode:22"] = (4, 0, 0)
        [snapshot] = first._pp_pd_headroom_snapshot()
        # One credit per decode DP: room on one DP cannot take a request bound for another.
        self.assertEqual(
            snapshot.credits, {"decode:20": (300, 2), "decode:22": (0, 0)}
        )
        self.assertEqual((snapshot.counted, snapshot.dsts), ([], {}))
        self.assertEqual(first._pp_pd_headroom_snapshot(), [])
        for _ in range(self.STAGES):
            stage = self._admit_stage()
            self.assertIsNone(stage._decode_credits)
            stage.handle_decode_headroom(snapshot)
            a = self._admit_req("a", origin_input_ids=[0] * 100, disagg_dst_dp="decode:20")
            b = self._admit_req("b", origin_input_ids=[0] * 50, disagg_dst_dp="decode:20")
            batch = SimpleNamespace(reqs=[a, b])
            stage._pp_pd_note_admitted(batch)
            # A later chunk of the same requests is not admitted again.
            stage._pp_pd_note_admitted(batch)
            # Admission spends each DP's report less what no report counts yet.
            self.assertEqual(
                stage._pp_pd_decode_left(),
                {"decode:20": [150, 0], "decode:22": [0, 0]},
            )
            # Bound by the relayed poll (decode allocated a) but the last report predates
            # the allocation: a's room is still not in the credit.
            a.pending_bootstrap = False
            stage.handle_decode_headroom(snapshot)
            self.assertEqual(stage._pp_pd_decode_left()["decode:20"], [150, 0])
            # A report that counts a; b aborted frees its room.
            stage.handle_decode_headroom(
                DecodeHeadroomReq(
                    credits={"decode:20": (200, 1), "decode:22": (0, 0)}, counted=["a"]
                )
            )
            self.assertEqual(stage._pp_pd_decode_left()["decode:20"], [150, 0])
            b.to_finish = FINISH_ABORT()
            self.assertEqual(stage._pp_pd_decode_left()["decode:20"], [200, 1])
            self.assertEqual(
                stage.disagg_prefill_bootstrap_queue.kv_manager.decode_headroom_stamps, {}
            )

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_decode_room"),
        "this tree has no per-DP decode credit (P overlay)",
    )
    def test_full_decode_dp_closes_and_admission_goes_on_for_the_others(self):
        from sglang.srt.managers.io_struct import DecodeHeadroomReq

        a, b = "decode:20", "decode:22"
        stage = self._admit_stage(
            waiting=[
                ("a1", dict(disagg_dst_dp=a, origin_input_ids=[0] * 60)),
                ("b1", dict(disagg_dst_dp=b, origin_input_ids=[0] * 100)),
                ("a2", dict(disagg_dst_dp=a, origin_input_ids=[0] * 70)),
                ("a3", dict(disagg_dst_dp=a, origin_input_ids=[0] * 10)),
                ("u", dict(origin_input_ids=[0] * 5)),
                ("b2", dict(disagg_dst_dp=b, origin_input_ids=[0] * 300)),
                ("n", dict(disagg_admit_noted=True, origin_input_ids=[0] * 9)),
                ("b3", dict(disagg_dst_dp=b, origin_input_ids=[0] * 400)),
                ("b4", dict(disagg_dst_dp=b, origin_input_ids=[0] * 50)),
            ]
        )
        stage.handle_decode_headroom(
            DecodeHeadroomReq(credits={a: (100, 4), b: (1000, 3)})
        )
        admitted, left = self._admit_pass(stage)
        # DP a closes at a2: a3 would fit but waits behind it (order within the DP). DP b
        # goes on until its request slots run out at b4. A request with no DP yet waits;
        # one admitted before (n) passes ungated.
        self.assertEqual(admitted, ["a1", "b1", "b2", "n", "b3"])
        self.assertEqual(left, {})
        self.assertEqual(dict(stage._decode_dp_holds), {a: 1, b: 1})
        self.assertEqual((stage._decode_credit_holds, stage._decode_unkeyed_waits), (1, 1))
        # The next pass reopens both DPs: a2 still waits for DP a, never for another DP.
        stage.waiting_queue = [r for r in stage.waiting_queue if r.rid not in admitted]
        stage.handle_decode_headroom(
            DecodeHeadroomReq(credits={a: (80, 4), b: (1000, 3)})
        )
        self.assertEqual(self._admit_pass(stage)[0], ["a2", "a3", "b4"])

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_decode_room"),
        "this tree has no per-DP decode credit (P overlay)",
    )
    def test_request_waits_until_pp0_relays_its_decode_dp_from_the_registration(self):
        # Decode ranks 20-21 are DP A (first rank 20), 22-23 DP B (first rank 22).
        for mgr in self.stages:
            mgr.decode_headroom = {}
        waiting = [("x", dict(bootstrap_room=1, origin_input_ids=[0] * 10))]
        stages = [self._admit_stage(mgr, waiting) for mgr in self.stages]
        for stage in stages:
            # y is not yet in the waiting queue: PP0 keys it there too.
            stage.disagg_prefill_bootstrap_queue.queue = [
                self._admit_req("y", bootstrap_room=2, origin_input_ids=[0] * 10)
            ]
        first, pp0 = stages[0], self.stages[0]
        for rank, room in ((1, 1), (0, 1), (3, 2)):
            self.receiver(rank, room)
        self.flush()
        # No report yet: nothing relayed, and admission stays ungated.
        self.assertEqual(first._pp_pd_headroom_snapshot(), [])
        # The first report of each DP arrives after its first registration.
        pp0._handle_bootstrap_message([b"HEADROOM", b"decode:20", b"500", b"1", b"3"])
        pp0._handle_bootstrap_message([b"HEADROOM", b"decode:22", b"500", b"1", b"3"])
        [snapshot] = first._pp_pd_headroom_snapshot()
        # y's room has only DP B's second rank so far: y waits for its DP.
        self.assertEqual(snapshot.dsts, {"x": "decode:20"})
        for stage in stages:
            stage.handle_decode_headroom(snapshot)
            self.assertEqual(self._admit_pass(stage)[0], ["x"])
        # Keyed once: the relayed key is PP0's too, so it is not sent again.
        self.assertEqual(first._pp_pd_headroom_snapshot(), [])
        # DP B's first rank registers y's room: keyed with no new report.
        self.receiver(2, 2)
        self.flush()
        [snapshot] = first._pp_pd_headroom_snapshot()
        self.assertEqual(snapshot.dsts, {"y": "decode:22"})
        for stage in stages:
            stage.handle_decode_headroom(snapshot)
            [y] = stage.disagg_prefill_bootstrap_queue.queue
            self.assertEqual(y.disagg_dst_dp, "decode:22")

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_decode_room"),
        "this tree has no per-DP decode credit (P overlay)",
    )
    def test_counted_and_aborted_requests_leave_their_own_decode_dp_only(self):
        mgr = MooncakeKVManager.__new__(MooncakeKVManager)
        mgr.decode_headroom = {b"10.0.0.1:7000": (3, 400, 4), b"10.0.0.2:7000": (5, 400, 4)}
        mgr.deferred_bootstrap = DeferredBootstrap(8)
        first = self._admit_stage(mgr)
        a, b = "10.0.0.1:7000", "10.0.0.2:7000"
        [snapshot] = first._pp_pd_headroom_snapshot()
        first.handle_decode_headroom(snapshot)
        r1 = self._admit_req("r1", bootstrap_room=1, disagg_dst_dp=a, origin_input_ids=[0] * 100)
        r2 = self._admit_req("r2", bootstrap_room=2, disagg_dst_dp=a, origin_input_ids=[0] * 50)
        r3 = self._admit_req("r3", bootstrap_room=3, disagg_dst_dp=b, origin_input_ids=[0] * 30)
        first._pp_pd_note_admitted(SimpleNamespace(reqs=[r1, r2, r3]))
        self.assertEqual(first._pp_pd_decode_left(), {a: [250, 2], b: [370, 3]})
        # Destinations from each DP, stamped with that DP's last report.
        info = lambda ip: SimpleNamespace(endpoint=ip, dst_port=7000)
        mgr._stamp_decode_headroom(1, info("10.0.0.1"))
        mgr._stamp_decode_headroom(3, info("10.0.0.2"))
        # DP a's next report counts r1; it says nothing of DP b's r3.
        mgr.decode_headroom[b"10.0.0.1:7000"] = (4, 300, 3)
        [snapshot] = first._pp_pd_headroom_snapshot()
        self.assertEqual(snapshot.counted, ["r1"])
        first.handle_decode_headroom(snapshot)
        self.assertEqual(first._pp_pd_decode_left(), {a: [250, 2], b: [370, 3]})
        # r2 aborted frees DP a's room only.
        r2.to_finish = FINISH_ABORT()
        self.assertEqual(first._pp_pd_decode_left(), {a: [300, 3], b: [370, 3]})
        self.assertEqual(list(mgr.decode_headroom_stamps), [3])

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_decode_room"),
        "this tree has no per-DP decode credit (P overlay)",
    )
    def test_decode_credit_is_identical_on_every_stage_from_relayed_fields_only(self):
        # Stage-local reports differ from PP0's: no stage but PP0 hears them for real.
        for mgr in self.stages:
            mgr.decode_headroom = {b"decode:20": (7, 9000, 9), b"decode:22": (7, 9000, 9)}
        pp0 = self.stages[0]
        pp0.decode_headroom = {b"decode:20": (1, 120, 4), b"decode:22": (1, 1000, 4)}
        for rank, room in ((0, 1), (2, 2), (2, 3), (0, 4)):
            self.receiver(rank, room)
        self.flush()
        waiting = [
            (rid, dict(bootstrap_room=room, origin_input_ids=[0] * n))
            for rid, room, n in (("a", 1, 100), ("b", 2, 600), ("c", 3, 500), ("d", 4, 15))
        ]
        stages = [self._admit_stage(mgr, waiting) for mgr in self.stages]
        [snapshot] = stages[0]._pp_pd_headroom_snapshot()
        # A report PP0 receives after its snapshot changes nothing until it is relayed.
        pp0.decode_headroom[b"decode:22"] = (2, 0, 0)
        for mgr in self.stages[1:]:
            mgr.deferred_bootstrap = DeferredBootstrap(8)
        results = []
        for stage in stages:
            stage.handle_decode_headroom(snapshot)
            results.append(self._admit_pass(stage))
        # DP A takes a and d; DP B takes b, then closes at c (1000 - 600 < 500).
        self.assertEqual(results[0], (["a", "b", "d"], {"decode:20": [5, 2]}))
        self.assertEqual(results, [results[0]] * self.STAGES)

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_headroom_snapshot"),
        "this tree has no decode headroom gate (P overlay)",
    )
    def test_decode_report_counts_a_request_only_after_its_destinations(self):
        mgr = MooncakeKVManager.__new__(MooncakeKVManager)
        mgr.decode_headroom = {b"10.0.0.1:7000": (3, 400, 4)}
        mgr.decode_headroom_stamps = {}
        mgr.deferred_bootstrap = DeferredBootstrap(8)
        info = lambda port: SimpleNamespace(endpoint="10.0.0.1", dst_port=port)
        # Only admitted rooms are stamped, each decode rank with its last report.
        mgr._stamp_decode_headroom(9, info(7000))
        self.assertEqual(mgr.decode_headroom_stamps, {})
        mgr.decode_headroom_stamps[9] = {}
        mgr._stamp_decode_headroom(9, info(7000))
        mgr._stamp_decode_headroom(9, info(7001))  # a decode rank that does not report
        self.assertEqual(
            mgr.decode_headroom_stamps, {9: {b"10.0.0.1:7000": 3, b"10.0.0.1:7001": 0}}
        )
        first = SchedulerDisaggregationPrefillMixin()
        first.waiting_queue = []
        queue = self._admit_queue()
        queue.kv_manager = mgr
        first.disagg_prefill_bootstrap_queue = queue
        r = self._admit_req("r", bootstrap_room=9)
        queue.admit_inflight = [r]
        # Report 3 came before r's destinations: it does not count r.
        [snapshot] = first._pp_pd_headroom_snapshot()
        self.assertEqual(snapshot.counted, [])
        # Decode's next report (sent after the destinations) does.
        mgr.decode_headroom[b"10.0.0.1:7000"] = (4, 300, 3)
        [snapshot] = first._pp_pd_headroom_snapshot()
        self.assertEqual(snapshot.counted, ["r"])

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_note_admitted"),
        "this tree has no ready-at-admit (P overlay)",
    )
    def test_unbound_last_chunk_waits_at_launch_and_early_sends_once_bound(self):
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler.chunked_req = None
        scheduler._pp_early_send_hold_loaded = False
        scheduler._pp_early_send_when_ready = True
        scheduler.pp_group = SimpleNamespace(is_last_rank=False)
        scheduler.disagg_prefill_early_send_pending = deque()
        scheduler.disagg_prefill_early_sent_rids = set()
        scheduler.disagg_prefill_early_send_stats = {"early": 0, "deferred": 0}
        scheduler._send_kv_chunk = Mock()
        queue = SimpleNamespace(just_bound=[])
        scheduler.disagg_prefill_bootstrap_queue = queue

        def last_chunk(rid, **fields):
            return self._admit_req(
                rid,
                extend_end=4,
                origin_input_ids=[0] * 4,
                metadata_buffer_index=0,
                discard_output_reason=None,
                return_logprob=False,
                return_sampling_mask=False,
                grammar=None,
                bootstrap_host="decode",
                disagg_kv_sender=SimpleNamespace(supports_host_tensor_indices=True),
                **fields,
            )

        unbound = last_chunk("unbound", disagg_admit_noted=True)
        bound = last_chunk("bound", disagg_admit_noted=True, pending_bootstrap=False)
        event = Mock()
        event.query.return_value = True
        batch = SimpleNamespace(reqs=[bound, unbound], forward_iter=5)
        scheduler._pp_pd_early_send_last_chunks(batch, None, event)
        # The bound request early-sends as under early; the unbound one waits.
        self.assertEqual(
            list(scheduler.disagg_prefill_early_send_pending),
            [(5, event, None, [(0, bound)])],
        )
        self.assertEqual(unbound.disagg_admit_stash, (5, event, None, 1))
        self.assertIsNone(bound.disagg_admit_stash)
        # A later forward is already queued when the relayed poll binds it.
        later = (6, event, None, [])
        scheduler.disagg_prefill_early_send_pending.append(later)
        unbound.pending_bootstrap = False
        queue.just_bound = [unbound]
        scheduler._pp_pd_send_bound()
        self.assertEqual(queue.just_bound, [])
        self.assertIsNone(unbound.disagg_admit_stash)
        # In forward order, so the flush before forward 5's result reaches it.
        self.assertEqual(
            list(scheduler.disagg_prefill_early_send_pending),
            [(5, event, None, [(0, bound)]), (5, event, None, [(1, unbound)]), later],
        )
        scheduler._pp_pd_flush_early_sends(5)
        self.assertEqual(scheduler.disagg_prefill_early_sent_rids, {"bound", "unbound"})
        self.assertEqual(scheduler._send_kv_chunk.call_count, 2)
        # Bound again (a second relayed WaitingForInput) sends nothing more.
        queue.just_bound = [unbound]
        scheduler._pp_pd_send_bound()
        scheduler._pp_pd_flush_early_sends(6)
        self.assertEqual(scheduler._send_kv_chunk.call_count, 2)


class _ReleaseStage(SchedulerDisaggregationPrefillMixin, SchedulerPPMixin):
    pass


class _StageStore:
    """Stage k's PP consensus store; a follower's write reaches PP0 at once."""

    def __init__(self, maps, k):
        self.maps, self.k = maps, k

    def __setitem__(self, key, value):
        self.maps[self.k][key] = value

    def pop(self, key, default=None):
        return self.maps[self.k].pop(key, default)

    def collect(self, key):
        return [m.get(key) for m in self.maps]


class TestPPReleaseFollowsPP0(CustomTestCase):
    """PPLOCAL: a free that waits on the stages' KV sends (an early-sent abort, a void
    round, a bound request's local release) happens on every stage at the pass PP0
    names it, once every stage reported its sends ended; no stage waits for its own."""

    MIXIN = "sglang.srt.managers.scheduler_pp_mixin"
    PREFILL = "sglang.srt.disaggregation.prefill"

    def _stages(self, n):
        maps = [{} for _ in range(n)]
        stages = []
        for k in range(n):
            s = _ReleaseStage()
            s.scheduler_stage_metrics = None
            s.pp_group = SimpleNamespace(is_first_rank=k == 0, is_last_rank=k == n - 1)
            s.attn_cp_cpu_group = s.attn_tp_cpu_group = None
            s.pp_release_sync_work_list = []
            s._pp_se_store = _StageStore(maps, k)
            s._pp_local_release_rounds = 2
            s._pp_local_release_stats = _new_release_stats()
            s.disagg_prefill_inflight_queue = []
            s.disagg_prefill_early_sent_rids = set()
            s.disagg_prefill_pending_chunk_rids = set()
            s.output_streamer = Mock()
            s.tree_cache = MagicMock()
            s.tree_cache.evictable_size.return_value = 0
            s.tree_cache.supports_mamba.return_value = False
            s.rows, s.freed, s.ended = 0, [], {}
            s.req_to_token_pool = SimpleNamespace(available_size=lambda s=s: s.rows)
            s.token_to_kv_pool_allocator = SimpleNamespace(available_size=lambda: 0)
            s.req_to_metadata_buffer_idx_allocator = Mock()
            s._apply_deferred_frees = Mock()
            stages.append(s)
        return stages, maps

    @staticmethod
    def _req(stage, rid="r", room=7, posted=True, **fields):
        base = dict(
            rid=rid,
            bootstrap_room=room,
            owner=stage,
            pending_bootstrap=False,
            wd_pending=False,
            wd_void=False,
            wd_hold_sends=False,
            return_routed_experts=False,
            return_logprob=False,
            disagg_abort_due=False,
            disagg_abort_sent=False,
            disagg_se_published=False,
            disagg_release_named=False,
            disagg_round=0,
            disagg_result_pass=1,
            disagg_fail_pass=None,
            finished_reason=None,
            to_finish=None,
            metadata_buffer_index=0,
            cache_request_handle=None,
            disagg_held_mamba=None,
            inflight_middle_chunks=0,
            discard_output_reason=None,
            kv=SimpleNamespace(holds_kv=True, holds_mamba=False),
            time_stats=MagicMock(),
            disagg_kv_sender=SimpleNamespace(
                poll_pp_consensus=lambda: KVPoll.Transferring,
                kv_mgr=SimpleNamespace(
                    # A stage that posted nothing has no job of it.
                    room_sends_ended=lambda r: stage.ended.get(r, not posted),
                    mamba_state_last=False,
                ),
                abort=Mock(),
            ),
        )
        base.update(fields)
        return SimpleNamespace(**base)

    @contextmanager
    def _passes(self, stages):
        """run(k): stage k's release phase of its next pass, as the PP loop orders it,
        with PP0's word relayed (pickled) to the later stages in pass order."""
        par = SimpleNamespace(pp_rank=0, pp_size=len(stages))
        boxes = [deque() for _ in stages]
        self.words = []

        def sync(data, group, rank, size, work, tag, window):
            if rank:
                return boxes[rank].popleft()
            self.words.append(data)
            for box in boxes[1:]:
                box.append(pickle.loads(pickle.dumps(data)))
            return data

        def release(req, cache, checkpoint):
            req.owner.rows += 1
            req.owner.freed.append((req.rid, req.owner._pp_release_pass))

        def run(k):
            par.pp_rank = k
            s = stages[k]
            polls, named = s._pp_pd_relay_prefill_release_polls()
            s.process_disagg_prefill_inflight_queue(pp_consensus_polls=polls)
            if s._wd_on:
                s._wd_requeue_voided(named)
            if named:
                s._pp_pd_release_named(named)
            if k:
                s._pp_pd_publish_ended()

        with (
            patch(f"{self.MIXIN}.get_parallel", lambda: par),
            patch(f"{self.MIXIN}.pp_sync_polls", sync),
            patch(
                f"{self.MIXIN}.poll_pp_consensus_and_all_reduce",
                lambda pollers, cp, tp: [int(p.poll_pp_consensus()) for p in pollers],
            ),
            patch(f"{self.PREFILL}.release_kv_cache", side_effect=release),
            patch(f"{self.PREFILL}.maybe_release_metadata_buffer"),
        ):
            yield run

    def _early_stage(self, last, event):
        s = _ReleaseStage()
        s.chunked_req = None
        s._pp_early_send_hold_loaded = False
        s._pp_early_send_when_ready = True
        s.pp_group = SimpleNamespace(is_first_rank=not last, is_last_rank=last)
        s.disagg_prefill_early_send_pending = deque()
        s.disagg_prefill_early_sent_rids = set()
        s.disagg_prefill_early_send_stats = {"early": 0, "deferred": 0}
        s.disagg_prefill_bootstrap_queue = SimpleNamespace(just_bound=[])
        s.forward_stream_ctx = nullcontext()
        s.device_module = SimpleNamespace(Event=lambda: event, current_stream=lambda: None)
        s._send_kv_chunk = Mock()
        return s

    def test_an_abort_before_the_last_stages_pop_leaves_the_early_sent_set_alike(self):
        # T8. The last stage skips an aborted request at its flush and the stage before
        # posts it: both still hold it as early-sent (set at the launch), both defer its
        # frees at the result, and only the stage that posted has a send to wait for.
        event = Mock()
        event.query.return_value = True
        stages = [self._early_stage(last, event) for last in (False, True)]
        reqs = []
        with patch(f"{self.PREFILL}.async_d2h", lambda t: t):
            for s in stages:
                req = self._req(
                    s, posted=False, extend_end=4, origin_input_ids=[0] * 4,
                    return_sampling_mask=False, grammar=None, bootstrap_host="decode",
                    disagg_admit_noted=False,
                    disagg_kv_sender=SimpleNamespace(supports_host_tensor_indices=True),
                )
                reqs.append(req)
                s._pp_pd_early_send_last_chunks(
                    SimpleNamespace(reqs=[req], forward_iter=5),
                    SimpleNamespace(next_token_ids=torch.tensor([3])),
                    event,
                )
            for s, req in zip(stages, reqs):
                req.finished_reason = FINISH_ABORT()
                s._pp_pd_flush_early_sends(5)
                s._pp_pd_settle_early_sends(SimpleNamespace(reqs=[req]))
        self.assertEqual([s.disagg_prefill_early_sent_rids for s in stages], [{"r"}, {"r"}])
        self.assertEqual([r.disagg_settle_deferred for r in reqs], [True, True])
        stages[0]._send_kv_chunk.assert_called_once()
        stages[1]._send_kv_chunk.assert_not_called()
        # Both take the abort-after-send path at the result.
        self.assertEqual([s._forget_early_sent(r) for s, r in zip(stages, reqs)], [True, True])

    def test_a_send_that_never_ends_holds_its_frees_and_never_stalls_the_stage(self):
        # T9. Stage 1's send of a bound request never ends: no stage sleeps or waits in
        # its release phase, nothing is freed, nothing is named.
        stages, maps = self._stages(2)
        stages[0].ended[7] = True
        reqs = [self._req(s) for s in stages]
        for s, req in zip(stages, reqs):
            s.disagg_prefill_inflight_queue = [req]
        with (
            self._passes(stages) as run,
            patch("time.sleep", side_effect=AssertionError("a release phase slept")),
        ):
            for _ in range(5):
                for k in range(2):
                    run(k)
        self.assertEqual([s.freed for s in stages], [[], []])
        self.assertEqual([s.disagg_prefill_inflight_queue for s in stages], [[r] for r in reqs])
        self.assertEqual(stages[0]._pp_local_release_stats["named"], 0)
        self.assertEqual(maps[1], {})
        self.assertEqual([w[3] for w in self.words], [[]] * 5)

    def test_pp0_names_a_request_only_once_every_stage_reported_its_send_ended(self):
        # T10. PP0's own send ended; it names the request only once every later stage's
        # report is in the store, and the word carries it as a position.
        stages, maps = self._stages(3)
        pp0 = stages[0]
        pp0.ended[7] = True
        req = self._req(pp0)
        pp0.disagg_prefill_inflight_queue = [req]
        key = "se:7:0"
        maps[1][key] = 1
        self.assertEqual(pp0._pp_pd_name_ready(), [0])
        maps[2][key] = 1
        self.assertEqual(pp0._pp_pd_name_ready(), [1])
        pp0.ended[7] = False
        self.assertEqual(pp0._pp_pd_name_ready(), [0])
        pp0.ended[7] = True
        with self._passes(stages) as run:
            run(0)
        self.assertEqual(self.words, [(["r"], [KVPoll.Transferring], None, [0])])
        self.assertEqual(pp0.freed, [("r", 1)])

    def test_every_stage_frees_at_the_pass_pp0_names_whatever_its_own_send_end(self):
        # T11. Three stages; stage 2's send ends three passes after the others'. In
        # lockstep and with PP0 ahead, every stage frees at the same pass and its
        # capacity equals PP0's after every pass (_pp_admit_check raises PPDiverged).
        ends = (1, 1, 4)
        passes = 8
        # Named at PP0's first pass after stage 2's report (at its pass 4): with PP0 two
        # passes ahead of stage 2 that comes two passes later.
        named_at = {"lockstep": 6, "lead": 8}
        orders = {
            "lockstep": [(n, k) for n in range(passes) for k in range(3)],
            "lead": [
                (n - k, k)
                for n in range(passes + 2)
                for k in range(3)
                if 0 <= n - k < passes
            ],
        }
        for name, order in orders.items():
            with self.subTest(order=name):
                stages, _ = self._stages(3)
                for s in stages:
                    s.disagg_prefill_inflight_queue = [self._req(s)]
                caps = {}
                with self._passes(stages) as run:
                    for n, k in order:
                        stages[k].ended[7] = n >= ends[k]
                        run(k)
                        caps[n, k] = stages[k]._pp_admit_caps()
                        if k:
                            stages[k]._pp_admit_check(caps[n, 0], "the release", n)
                freed = [s.freed for s in stages]
                self.assertEqual(len(freed[0]), 1)
                self.assertEqual(freed, [freed[0]] * 3)
                self.assertEqual(freed[0][0][1], named_at[name])
                self.assertTrue(all(r.disagg_locally_released for s in stages
                                    for r in s.disagg_prefill_inflight_queue))

    def test_an_early_sent_request_aborted_at_its_result_is_retired_once_named(self):
        # T12. At its result nothing of an aborted early-sent request is freed and its
        # sender is told (its queued jobs drop); it waits in the inflight queue and is
        # retired once, on every stage, at the pass PP0 names it. A request still
        # pending its binding (nothing of it sent anywhere) retires there.
        stages, _ = self._stages(2)
        batch_reqs = []
        for k, s in enumerate(stages):
            s.batch_result_processor = MagicMock()
            s.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
            s.metrics_reporter = MagicMock()
            s.maybe_send_health_check_signal = Mock()
            s.disagg_prefill_early_sent_rids = {"r"}
            r = self._req(s, posted=k == 0, finished_reason=FINISH_ABORT())
            plain = self._req(
                s, rid="plain", room=8, finished_reason=FINISH_ABORT(), pending_bootstrap=True
            )
            batch_reqs.append((r, plain))
            result = SimpleNamespace(
                logits_output=None, next_token_ids=torch.tensor([3, 3]),
                extend_input_len_per_req=None, extend_logprob_start_len_per_req=None,
                copy_done=None, auxiliary_host_output=None, routed_experts_output=None,
                indexer_topk_output=None, next_draft_input=None, can_run_cuda_graph=False,
            )
            batch = SimpleNamespace(
                reqs=[r, plain], spec_info=None, prefill_stats=None, dp_cooperation_info=None
            )
            with patch(f"{self.PREFILL}.release_kv_cache") as rel, patch(
                f"{self.PREFILL}.maybe_release_metadata_buffer"
            ):
                s.process_batch_result_disagg_prefill(batch, result)
            self.assertEqual([c.args[0] for c in rel.call_args_list], [plain])
            r.disagg_kv_sender.abort.assert_called_once()
            plain.disagg_kv_sender.abort.assert_called_once()
            s.output_streamer.stream_output.assert_called_once_with([plain], False)
            s.output_streamer.reset_mock()
            self.assertEqual(s.disagg_prefill_inflight_queue, [r])
            self.assertTrue(r.disagg_abort_due)
        with self._passes(stages) as run:
            for n in range(5):
                stages[0].ended[7] = n >= 2
                for k in range(2):
                    run(k)
        for s, (r, _) in zip(stages, batch_reqs):
            self.assertEqual(s.freed, [("r", 3)])
            r.disagg_kv_sender.abort.assert_called_once()
            streamed = [c.args[0] for c in s.output_streamer.stream_output.call_args_list]
            self.assertEqual([reqs for reqs in streamed if reqs], [[r]])
            self.assertEqual(s.disagg_prefill_inflight_queue, [])

    def test_a_void_round_one_stage_posted_requeues_at_the_named_pass_everywhere(self):
        # T13. Stage 0 posted its good KV of a voided round, stage 1 held its own: both
        # requeue the request at the pass PP0 names it, once stage 0's send ended.
        stages, _ = self._stages(2)
        requeued = []
        for k, s in enumerate(stages):
            s._wd_on = True
            s._wd_relay_word = Mock(return_value=None)
            r = self._req(s, posted=k == 0, wd_void=True, wd_pending=True)
            s.disagg_prefill_inflight_queue = [r]
            s._wd_voided = [r]
            s._wd_requeue = Mock(
                side_effect=lambda req, s=s: requeued.append((req.owner, s._pp_release_pass))
            )
        with self._passes(stages) as run:
            for n in range(5):
                stages[0].ended[7] = n >= 3
                for k in range(2):
                    run(k)
                if n < 3:
                    self.assertEqual(requeued, [])
        self.assertEqual(requeued, [(stages[0], 4), (stages[1], 4)])
        self.assertEqual([s.disagg_prefill_inflight_queue for s in stages], [[], []])

    @staticmethod
    def _counted_sender(sends):
        mgr = SimpleNamespace(_room_sends={7: sends}, mamba_state_last=False)
        mgr.room_sends_ended = MethodType(MooncakeKVManager.room_sends_ended, mgr)
        return SimpleNamespace(
            poll_pp_consensus=lambda: KVPoll.Failed, kv_mgr=mgr, abort=Mock()
        )

    def test_an_abort_with_an_earlier_chunk_in_flight_is_freed_once_it_ends(self):
        # T15. A two-chunk request: both stages posted its first chunk; the last stage
        # skipped its last chunk (aborted since launch), so its first chunk is the one
        # job it has, still in flight. The abort fails the room at once; nothing is
        # named or freed until that job ends, then both stages free it in one pass.
        stages, _ = self._stages(2)
        jobs = [_RoomSends(), _RoomSends()]
        jobs[0].posted = jobs[0].done = 2
        jobs[1].posted = 1
        reqs = []
        for s, sends in zip(stages, jobs):
            r = self._req(
                s, finished_reason=FINISH_ABORT(), disagg_kv_sender=self._counted_sender(sends)
            )
            s._pp_pd_abort_after_send(r)
            reqs.append(r)
        with self._passes(stages) as run:
            for n in range(6):
                if n == 3:
                    jobs[1].done = 1
                for k in range(2):
                    run(k)
                if n < 4:
                    self.assertEqual([s.freed for s in stages], [[], []])
        self.assertEqual([s.freed for s in stages], [[("r", 5)], [("r", 5)]])
        for s, r in zip(stages, reqs):
            r.disagg_kv_sender.abort.assert_called_once()
            self.assertEqual(s.disagg_prefill_inflight_queue, [])

    def test_a_follower_reports_a_request_once_and_forgets_it_once(self):
        # T18. Per follower, one PUT and one DELETE of a released request's key: none
        # again after the naming, while it waits for the consensus.
        stages, maps = self._stages(3)
        ops = []

        class Counted(_StageStore):
            def __setitem__(self, key, value):
                ops.append(("put", self.k))
                super().__setitem__(key, value)

            def pop(self, key, default=None):
                ops.append(("del", self.k))
                return super().pop(key, default)

        for k, s in enumerate(stages):
            s._pp_se_store = Counted(maps, k)
            s.disagg_prefill_inflight_queue = [self._req(s)]
            s.ended[7] = True
        with self._passes(stages) as run:
            for n in range(5):
                for k in range(3):
                    run(k)
        self.assertEqual(len(stages[0].freed), 1)
        for k in (1, 2):
            self.assertEqual(
                [op for op, at in ops if at == k], ["put", "del"], f"stage {k}"
            )

    def test_an_aborted_void_is_retired_not_requeued(self):
        # T19. A request both voided and aborted is named once and retired on every
        # stage; it is not requeued.
        stages, _ = self._stages(2)
        for s in stages:
            s._wd_on = True
            s._wd_relay_word = Mock(return_value=None)
            r = self._req(
                s, wd_void=True, disagg_abort_due=True, disagg_abort_sent=True,
                finished_reason=FINISH_ABORT(),
            )
            s.disagg_prefill_inflight_queue = [r]
            s._wd_voided = [r]
            s._wd_requeue = Mock()
            s.ended[7] = True
        with self._passes(stages) as run:
            for n in range(3):
                for k in range(2):
                    run(k)
        for s in stages:
            s._wd_requeue.assert_not_called()
            self.assertEqual(s.freed, [("r", 2)])
            self.assertEqual(s.disagg_prefill_inflight_queue, [])

    def test_a_request_that_fails_its_bootstrap_takes_its_report_away(self):
        # T20. A pending request a follower reported (a void) fails its bootstrap: it
        # leaves the queue with its se: key popped.
        stages, maps = self._stages(2)
        s = stages[1]
        failure = Mock(side_effect=RuntimeError("bootstrap failed"))
        req = self._req(
            s, posted=False, pending_bootstrap=True, wd_void=True,
            disagg_kv_sender=SimpleNamespace(
                failure_exception=failure,
                kv_mgr=SimpleNamespace(room_sends_ended=lambda r: True),
            ),
        )
        s.disagg_prefill_inflight_queue = [req]
        s._pp_pd_publish_ended()
        self.assertEqual(maps[1], {"se:7:0": 1})
        s.metrics_reporter = SimpleNamespace(enable_metrics=False)
        with (
            patch(f"{self.PREFILL}.get_parallel", lambda: SimpleNamespace(tp_rank=0)),
            patch(f"{self.PREFILL}.release_kv_cache"),
            patch(f"{self.PREFILL}.maybe_release_metadata_buffer"),
            patch(f"{self.PREFILL}.prepare_abort"),
        ):
            s.process_disagg_prefill_inflight_queue(pp_consensus_polls=[KVPoll.Failed])
        failure.assert_called_once()
        self.assertEqual(s.disagg_prefill_inflight_queue, [])
        self.assertEqual(maps[1], {})

    def test_a_void_requeue_starts_a_round_an_old_report_cannot_name(self):
        # T21. _wd_requeue bumps the round, so the key moves: a follower's report of the
        # old round (its DELETE not yet at PP0) does not name the new one.
        stages, maps = self._stages(2)
        pp0 = stages[0]
        pp0.ended[7] = True
        pp0.waiting_queue, pp0.processed_tokens_counter = [], 0
        pp0._wd_stats = {"requeued": 0}
        req = self._req(
            pp0, wd_void=True, grammar=None, output_ids=[], wd_posted=False,
            reset_for_retract=Mock(), advance_cache_request_handle=Mock(),
        )
        pp0.disagg_prefill_inflight_queue = [req]
        maps[1][pp0._pp_pd_se_key(req)] = 1
        self.assertEqual(pp0._pp_pd_name_ready(), [1])
        with patch(f"{self.PREFILL}.release_kv_cache"):
            pp0._wd_requeue(req)
        self.assertEqual(pp0.waiting_queue, [req])
        # Its new round is voided too, and stage 1's old report is still there.
        req.wd_void = True
        self.assertEqual(pp0._pp_pd_name_ready(), [0])
        maps[1][pp0._pp_pd_se_key(req)] = 1
        self.assertEqual(pp0._pp_pd_name_ready(), [1])

    @staticmethod
    def _failing_sender(sends, state, reason=None):
        """A mooncake sender of room 7 whose relayed poll is state["poll"]; abort()
        fails the room (the consensus reads Failed from then on)."""
        mgr = SimpleNamespace(
            _room_sends={7: sends},
            mamba_state_last=False,
            failure_lock=threading.Lock(),
            failure_records={} if reason is None else {7: reason},
        )
        mgr.room_sends_ended = MethodType(MooncakeKVManager.room_sends_ended, mgr)
        mgr.forget_room_sends = MethodType(MooncakeKVManager.forget_room_sends, mgr)
        sender = SimpleNamespace(
            bootstrap_room=7,
            kv_mgr=mgr,
            poll_pp_consensus=lambda: state["poll"],
            abort=Mock(side_effect=lambda: state.update(poll=KVPoll.Failed)),
            failure_exception=Mock(side_effect=KVTransferError(7, "failed")),
        )
        sender.forget_sends = MethodType(MooncakeKVSender.forget_sends, sender)
        return sender

    def _failure_stages(self, jobs, state, **fields):
        stages, maps = self._stages(len(jobs))
        reqs = []
        for k, (s, sends) in enumerate(zip(stages, jobs)):
            s.metrics_reporter = SimpleNamespace(enable_metrics=False)
            s._release_aborted_request = Mock()
            s.mamba_freed = []
            s.req_to_token_pool.mamba_allocator = SimpleNamespace(
                free=lambda idx, s=s: s.mamba_freed.append(s._pp_release_pass)
            )
            sender = self._failing_sender(sends, state, "Session failed" if k == 0 else None)
            reqs.append(self._req(s, disagg_kv_sender=sender, **fields))
        return stages, maps, reqs

    @contextmanager
    def _failure_passes(self, stages):
        with self._passes(stages) as run, patch(
            f"{self.PREFILL}.get_parallel", lambda: SimpleNamespace(tp_rank=0)
        ):
            yield run

    def _assert_retired_once(self, stages, reqs, freed_at, failure_cleanup=True):
        for s, r in zip(stages, reqs):
            self.assertEqual(s.disagg_prefill_inflight_queue, [])
            r.disagg_kv_sender.abort.assert_called_once()
            self.assertEqual(
                r.disagg_kv_sender.failure_exception.call_count, int(failure_cleanup)
            )
            self.assertEqual(r.disagg_kv_sender.kv_mgr._room_sends, {})
            self.assertIsInstance(r.finished_reason, FINISH_ABORT)
            self.assertEqual(s._pp_local_release_stats["named"], 1)
        self.assertEqual({r.disagg_kv_sender.abort.call_count for r in reqs}, {1})
        self.assertEqual(freed_at, [freed_at[0]] * len(stages))

    def test_a_consensus_failure_frees_only_once_this_stages_job_ended(self):
        # T22. Stage 0's transfer fails; the relayed consensus is Failed on both stages
        # while stage 1's job of the room is in flight (posted 1, done 0). Nothing is
        # freed anywhere until that job ends; then both free it in one pass.
        jobs = [_RoomSends(), _RoomSends()]
        jobs[0].posted = jobs[0].done = 1
        jobs[1].posted = 1
        state = {"poll": KVPoll.Failed}
        stages, _, reqs = self._failure_stages(jobs, state)
        for s, r in zip(stages, reqs):
            s.disagg_prefill_inflight_queue = [r]
        with self._failure_passes(stages) as run:
            for n in range(6):
                if n == 3:
                    jobs[1].done = 1
                for k in range(2):
                    run(k)
                if n < 4:
                    self.assertEqual([s.freed for s in stages], [[], []])
                    self.assertTrue(all(r.disagg_abort_due for r in reqs))
        self.assertEqual([s.freed for s in stages], [[("r", 5)], [("r", 5)]])
        self._assert_retired_once(stages, reqs, [s.freed for s in stages])
        self.assertIn("Session failed", reqs[0].finished_reason.message)
        for s, r in zip(stages, reqs):
            streamed = [c.args[0] for c in s.output_streamer.stream_output.call_args_list]
            self.assertEqual([reqs for reqs in streamed if reqs], [[r]])

    def test_a_naming_voted_before_the_consensus_failed_it_is_not_taken(self):
        # T22b. PP0 names a released request in the pass whose consensus fails it, and
        # STATE_DST released stage 1's parked state after the vote: the naming of its
        # earlier kind is not taken; the held main slot waits for that state job.
        jobs = [_RoomSends(), _RoomSends()]
        state = {"poll": KVPoll.Transferring}
        held = [torch.tensor(3)]
        stages, maps, reqs = self._failure_stages(jobs, state)
        for s, r in zip(stages, reqs):
            s.disagg_prefill_inflight_queue = [r]
            r.disagg_held_mamba = list(held)
            r.kv.holds_kv = False
        with self._failure_passes(stages) as run:
            run(0)
            run(1)  # stage 1 reports its sends of the round ended
            self.assertEqual(maps[1], {"se:7:0": 1})
            state["poll"] = KVPoll.Failed
            run(0)
            jobs[1].state_posted = 1  # STATE_DST, after PP0's vote
            run(1)
            for n in range(4):
                if n == 2:
                    jobs[1].state_done = 1
                for k in range(2):
                    run(k)
                if n < 3:
                    self.assertEqual([s.mamba_freed for s in stages], [[], []])
        self.assertEqual([s.mamba_freed for s in stages], [[6], [6]])
        for r in reqs:
            self.assertEqual(r.disagg_round, 1)

    def _abort_stage(self, s, waiting=()):
        s._deferred_responses = None
        s.chunked_req = None
        s.mm_receiver = None
        s.dllm_config = None
        s.waiting_queue = list(waiting)
        s.grammar_manager = Mock()
        s.beam_coordinator = Mock()
        s.send_abort_output = Mock()
        s.disaggregation_mode = DisaggregationMode.PREFILL
        s.disagg_prefill_bootstrap_queue = SimpleNamespace(queue=[])
        s.collect_inflight_reqs = lambda: []

    def _abort_request(self, s):
        with patch("sglang.srt.managers.scheduler._make_abort_req"), patch(
            f"{self.PREFILL}.get_parallel", lambda: SimpleNamespace(tp_rank=0)
        ):
            Scheduler.abort_request(s, AbortReq(rid="r"))

    def test_an_inflight_abort_req_waits_for_the_naming(self):
        # T23. AbortReq for a bound inflight request: on every stage at once it is
        # abort-due in a new round (a report of its earlier kind cannot name it), and it
        # is freed in one pass once stage 1's job in flight ended.
        jobs = [_RoomSends(), _RoomSends()]
        jobs[0].posted = jobs[0].done = 1
        jobs[1].posted = 1
        state = {"poll": KVPoll.Transferring}
        stages, maps, reqs = self._failure_stages(jobs, state)
        for s, r in zip(stages, reqs):
            self._abort_stage(s)
            s.disagg_prefill_inflight_queue = [r]
        maps[1]["se:7:0"] = 1  # stage 1's report of its earlier kind
        reqs[1].disagg_se_published = True
        for s in stages:
            self._abort_request(s)
        self.assertTrue(all(r.disagg_abort_due for r in reqs))
        self.assertEqual([r.disagg_round for r in reqs], [1, 1])
        self.assertEqual(maps[1], {})
        with self._failure_passes(stages) as run:
            for n in range(6):
                if n == 3:
                    jobs[1].done = 1
                for k in range(2):
                    run(k)
                if n < 4:
                    self.assertEqual([s.freed for s in stages], [[], []])
        self.assertEqual([s.freed for s in stages], [[("r", 5)], [("r", 5)]])
        self._assert_retired_once(stages, reqs, [s.freed for s in stages])

    def test_a_bootstrap_failure_after_a_send_on_arrival_waits_for_the_counts(self):
        # T24. prefill_complete: stage 0 sent a parked request on arrival (its job in
        # flight), then the relayed consensus fails its bootstrap. Neither stage frees
        # it until that job ends; then both do in one pass.
        jobs = [_RoomSends(), _RoomSends()]
        jobs[0].posted = 1
        state = {"poll": KVPoll.Failed}
        stages, _, reqs = self._failure_stages(jobs, state, pending_bootstrap=True)
        for k, (s, r) in enumerate(zip(stages, reqs)):
            s._pp_pd_send_on_arrival = True
            r.disagg_sent_on_arrival = k == 0
            s.disagg_prefill_inflight_queue = [r]
        with self._failure_passes(stages) as run:
            for n in range(6):
                if n == 3:
                    jobs[0].done = 1
                for k in range(2):
                    run(k)
                if n < 3:
                    self.assertEqual([s.freed for s in stages], [[], []])
        self.assertEqual([s.freed for s in stages], [[("r", 4)], [("r", 4)]])
        self._assert_retired_once(stages, reqs, [s.freed for s in stages])
        self.assertFalse(any(r.pending_bootstrap for r in reqs))

    def test_a_waiting_abort_of_a_voided_request_holds_its_slot_until_its_state_job_ends(
        self,
    ):
        # T25. A voided request is back in the waiting queue (round 1) holding its round-0
        # main slot; STATE_DST released stage 0's parked state as a job after the requeue.
        # An AbortReq in the waiting queue keeps the slot on every stage until that job
        # ends, then frees it in one pass and leaves no job counts behind.
        jobs = [_RoomSends(), _RoomSends()]
        jobs[0].state_posted = 1
        state = {"poll": KVPoll.Transferring}
        stages, _, reqs = self._failure_stages(
            jobs, state, disagg_round=1, kv=SimpleNamespace(holds_kv=False, holds_mamba=False)
        )
        for s, r in zip(stages, reqs):
            r.disagg_held_mamba = [torch.tensor(3)]
            self._abort_stage(s, waiting=[r])
            self._abort_request(s)
            self.assertEqual(s.waiting_queue, [])
            self.assertEqual(s.disagg_prefill_inflight_queue, [r])
            s.send_abort_output.assert_called_once()
        with self._failure_passes(stages) as run:
            for n in range(6):
                if n == 3:
                    jobs[0].state_done = 1
                for k in range(2):
                    run(k)
                if n < 3:
                    self.assertEqual([s.mamba_freed for s in stages], [[], []])
        self.assertEqual([s.mamba_freed for s in stages], [[4], [4]])
        self._assert_retired_once(stages, reqs, [s.mamba_freed for s in stages])
        for s in stages:
            # Reported by abort_request; the retire does not stream it again.
            for call in s.output_streamer.stream_output.call_args_list:
                self.assertTrue(all(r.finished_output for r in call.args[0]))


class TestMambaStateLastPipelined(CustomTestCase):
    """SGLANG_PD_MAMBA_STATE_LAST: PP prefill stages to decode attention TP ranks
    under the early policy (K3.1, scaled down): every stage concludes to decode."""

    STAGES = 3
    RANKS = 4

    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.wire = deque()
        self.stages = []
        for stage in range(self.STAGES):
            mgr = self.manager("prefill", 10 + stage)
            mgr.pp_rank, mgr.pp_size = stage, self.STAGES
            mgr._prefill_unique_rank = Mock(return_value=stage)
            self.stages.append(mgr)
        self.ranks = [self.manager("decode", 20 + rank) for rank in range(self.RANKS)]

    def manager(self, ip, port):
        mgr = TestAllocationIntegration.manager(self, ip, port)
        mgr.defer_decode_allocation = False
        mgr.deferred_bootstrap = None
        return mgr

    def flush(self):
        delivered = []
        while self.wire:
            endpoint, msg = self.wire.popleft()
            port = int(endpoint.rsplit(":", 1)[1])
            if endpoint.startswith("tcp://prefill:"):
                self.stages[port - 10]._handle_bootstrap_message(msg)
                continue
            mgr = self.ranks[port - 20]
            room, status, rank, reason = mgr.parse_kv_status_message(msg)
            delivered.append((port - 20, status))
            mgr.apply_prefill_status(
                bootstrap_room=room,
                status=status,
                prefill_rank=rank,
                failure_reason=reason,
            )
        return sorted(delivered, key=lambda d: (d[0], str(d[1])))

    def senders(self, room=1):
        return [MooncakeKVSender(mgr, "prefill:8998", room) for mgr in self.stages]

    def receiver(self, rank, room=1):
        mgr = self.ranks[rank]
        receiver = MooncakeKVReceiver(mgr, "prefill:8998", room)
        receiver.bootstrap_infos = [
            {"rank_ip": "prefill", "rank_port": 10 + stage}
            for stage in range(self.STAGES)
        ]
        mgr.prefill_info_table = {
            receiver.bootstrap_addr: PrefillServerInfo(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=self.STAGES,
                page_size=1,
                kv_cache_dtype=None,
                follow_bootstrap_room=True,
                decode_allocation_policy="early",
                target_tp_rank=0,
                target_tp_ranks=[0],
                target_cp_ranks=[0],
                target_pp_ranks=list(range(self.STAGES)),
                required_dst_info_num=self.RANKS,
                required_prefill_response_num=self.STAGES,
            )
        }

        def connect(info):
            target = f"tcp://prefill:{info['rank_port']}"
            sock = SimpleNamespace(
                send_multipart=lambda msg: self.wire.append((target, msg))
            )
            return sock, threading.Lock()

        receiver._connect_to_bootstrap_server = connect
        with patch.object(receiver, "_setup_bootstrap_infos"):
            receiver.init(0)
        return receiver

    def targets(self):
        return [("decode", 20 + rank) for rank in range(self.RANKS)]

    def state_last(self, mgrs):
        for mgr in mgrs:
            mgr.mamba_state_last = True
            mgr.state_last_rooms, mgr.state_waits = {}, {}

    def deferred_destinations(self, room=1):
        """Every decode rank sends its destinations without the mamba slot."""
        senders = self.senders(room)
        receivers = [self.receiver(rank, room) for rank in range(self.RANKS)]
        metadata = []
        for receiver in receivers:
            for info in receiver.bootstrap_infos:
                info["is_dummy"] = False
            receiver.send_metadata(
                np.arange(2, dtype=np.int32),
                aux_index=0,
                state_indices=[[3], []],
                state_deferred=True,
            )
            metadata += list(self.wire)
            self.wire.clear()
        return senders, receivers, metadata

    def test_state_last_flag_off_keeps_destinations_and_statuses(self):
        mgr = self.ranks[0]
        kwargs = dict(
            bootstrap_room=1,
            required_dst_info_num=1,
            kv_indices=np.arange(2, dtype=np.int32),
            aux_index=0,
            state_indices=[[3], [5]],
            decode_prefix_len=0,
        )
        plain = mgr.build_receiver_metadata_message(is_dummy=False, **kwargs)
        self.assertEqual(len(plain), 10)
        dummy = mgr.build_receiver_metadata_message(
            is_dummy=True, state_deferred=True, **kwargs
        )
        self.assertEqual(len(dummy), 10)
        # Flag off, a Transferring status is ignored as before.
        senders = self.senders()
        receivers = [self.receiver(rank) for rank in range(self.RANKS)]
        self.stages[0].send_kv_status_message(
            targets=self.targets(), bootstrap_room=1, status=KVPoll.Transferring
        )
        self.flush()
        self.assertEqual({r.poll() for r in receivers}, {KVPoll.WaitingForInput})
        # kv_send_ended is the old predicate while the flag is off.
        stage = self.stages[1]
        stage.state_waits = {1: [1, []]}
        for status in (
            None,
            KVPoll.Failed,
            KVPoll.Bootstrapping,
            KVPoll.WaitingForInput,
            KVPoll.Transferring,
            KVPoll.Success,
        ):
            for outstanding in (0, 1):
                if status is None:
                    stage.request_status.pop(1, None)
                else:
                    stage.request_status[1] = status
                stage._staging_outstanding[1] = outstanding
                self.assertEqual(
                    stage.kv_send_ended(1),
                    status in (None, KVPoll.Success, KVPoll.Failed)
                    and outstanding == 0,
                )

    def test_state_last_trigger_is_every_stage_before_the_last(self):
        self.state_last(self.ranks)
        senders, receivers, metadata = self.deferred_destinations()
        self.assertEqual(len(metadata), self.RANKS * self.STAGES)
        for _, msg in metadata:
            self.assertEqual(msg[10], b"1")
            self.assertEqual(unpack_int_lists(msg[6], "i"), [[3], []])
        self.assertFalse(any(r.kv_landed() for r in receivers))
        # The last stage is not a trigger stage.
        self.stages[2].conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=self.targets()
        )
        self.flush()
        self.assertFalse(any(r.kv_landed() for r in receivers))
        for stage in (0, 1):
            self.stages[stage].send_kv_status_message(
                targets=self.targets(), bootstrap_room=1, status=KVPoll.Transferring
            )
            self.assertEqual(
                self.flush(), [(r, KVPoll.Transferring) for r in range(self.RANKS)]
            )
            self.assertEqual({r.kv_landed() for r in receivers}, {stage == 1})

        # The decode poll turns the trigger into a rank-agreed Success; a failure wins.
        def reqs(pending):
            return [
                SimpleNamespace(mamba_state_pending=pending, kv_receiver=r)
                for r in receivers
            ]

        with patch(
            "sglang.srt.disaggregation.utils.all_reduce_flags",
            side_effect=lambda flags, group, op: flags,
        ):
            polls = poll_and_all_reduce_state_last(receivers, None, reqs(True), None)
            self.assertEqual(set(polls), {int(KVPoll.Success)})
            # Not Success until every stage concluded (with its state).
            polls = poll_and_all_reduce_state_last(receivers, None, reqs(False), None)
            self.assertNotIn(int(KVPoll.Success), polls)
            failed = Mock(poll=Mock(return_value=KVPoll.Failed))
            polls = poll_and_all_reduce_state_last(
                [failed], None, reqs(True)[:1], None
            )
            self.assertEqual(polls, [int(KVPoll.Failed)])
        for stage in (0, 1):
            self.stages[stage].conclude_transfer(
                bootstrap_room=1, status=KVPoll.Success, targets=self.targets()
            )
        self.flush()
        self.assertEqual({r.poll() for r in receivers}, {KVPoll.Success})
        for receiver in receivers:
            receiver.clear()
        for mgr in self.ranks:
            self.assertNotIn(1, mgr.state_last_rooms)

    def parked_stage(self, stage_index=0):
        """A prefill stage with decode rank 0's deferred destinations."""
        self.state_last(self.stages + self.ranks)
        stage = self.stages[stage_index]
        stage.kv_args = SimpleNamespace(state_types=[StateType.DSA, StateType.MAMBA])
        stage._init_state_last()
        senders, receivers, metadata = self.deferred_destinations()
        port = f"tcp://prefill:{10 + stage_index}"
        info = TransferInfo.from_zmq(next(m for e, m in metadata if e == port))
        stage.transfer_infos[1] = {info.mooncake_session_id: info}
        chunk = TransferKVChunk(
            room=1,
            prefill_kv_indices=np.arange(2, dtype=np.int32),
            index_slice=slice(0, 2),
            is_last_chunk=True,
            prefill_aux_index=0,
            state_indices=[[7], [9]],
        )
        receivers[0].send_state_destinations([[], [42]])
        state_dst = next(m for e, m in self.wire if e == port)
        self.wire.clear()
        return stage, senders[stage_index], info, chunk, state_dst

    @unittest.skipUnless(
        hasattr(MooncakeKVManager, "_handle_state_dst"),
        "this tree has no prefill side of SGLANG_PD_MAMBA_STATE_LAST",
    )
    def test_state_last_stage_sends_parked_state_at_state_dst(self):
        stage, sender, info, chunk, state_dst = self.parked_stage()
        self.assertTrue(info.state_deferred)
        self.assertEqual(info.dst_state_indices, [[3], []])
        jobs = Queue()
        # The last chunk sends the KV and the other states; the mamba state waits.
        self.assertEqual(stage._park_mamba_state(chunk, info, jobs), ([[7], None], True))
        stage._kv_landed(1, 1, self.targets())
        self.assertEqual(
            self.flush(), [(r, KVPoll.Transferring) for r in range(self.RANKS)]
        )
        # The KV's pages may go; the room stays open for the state.
        self.assertTrue(stage.kv_send_ended(1))
        self.assertNotIn(stage.request_status[1], (KVPoll.Success, KVPoll.Failed))
        self.assertTrue(stage._handle_state_dst(state_dst))
        self.assertEqual(info.dst_state_indices, [[3], [42]])
        self.assertFalse(info.state_deferred)
        job = jobs.get_nowait()
        self.assertEqual(
            (job.room, job.state_session, job.is_last_chunk, job.prefill_aux_index),
            (1, info.mooncake_session_id, True, None),
        )
        self.assertEqual((len(job.prefill_kv_indices), job.state_indices), (0, [None, [9]]))
        # A repeated STATE_DST sends nothing more.
        self.assertTrue(stage._handle_state_dst(state_dst))
        self.assertTrue(jobs.empty())
        # The state job's send concludes the stage.
        stage._mamba_state_sent(1)
        self.assertEqual(self.flush(), [(r, KVPoll.Success) for r in range(self.RANKS)])
        self.assertNotIn(1, stage.state_waits)
        # STATE_DST for a closed room is dropped.
        sender.clear()
        self.flush()
        self.assertTrue(stage._handle_state_dst(state_dst))
        self.assertTrue(jobs.empty())

    @unittest.skipUnless(
        hasattr(MooncakeKVManager, "_handle_state_dst"),
        "this tree has no prefill side of SGLANG_PD_MAMBA_STATE_LAST",
    )
    def test_state_last_state_dst_before_last_chunk_rides_with_it(self):
        stage, _, info, chunk, state_dst = self.parked_stage(self.STAGES - 1)
        jobs = Queue()
        self.assertTrue(stage._handle_state_dst(state_dst))
        self.assertTrue(jobs.empty())
        self.assertEqual(stage._park_mamba_state(chunk, info, jobs), ([[7], [9]], False))
        self.assertEqual(stage._parked_states, {})

    @unittest.skipUnless(
        hasattr(MooncakeKVManager, "_handle_state_dst"),
        "this tree has no prefill side of SGLANG_PD_MAMBA_STATE_LAST",
    )
    def test_state_last_abort_while_stage_holds_state(self):
        stage, sender, info, chunk, state_dst = self.parked_stage()
        jobs = Queue()
        stage._park_mamba_state(chunk, info, jobs)
        stage._kv_landed(1, 1, self.targets())
        self.flush()
        sender.abort()
        self.assertEqual({status for _, status in self.flush()}, {KVPoll.Failed})
        self.assertEqual((stage._parked_states, stage.state_waits), ({}, {}))
        self.assertTrue(stage.kv_send_ended(1))
        # A state send already in flight concludes nothing; a late STATE_DST sends nothing.
        stage._mamba_state_sent(1)
        self.assertEqual(self.flush(), [])
        self.assertTrue(stage._handle_state_dst(state_dst))
        self.assertTrue(jobs.empty())

    @unittest.skipUnless(
        hasattr(MooncakeKVManager, "_handle_state_dst"),
        "this tree has no prefill side of SGLANG_PD_MAMBA_STATE_LAST",
    )
    def test_state_last_abort_counts_a_released_state_job_until_it_ends(self):
        # T17. STATE_DST released the parked state as its own job and the worker took
        # it; then the request is aborted. Its sends end (and PP0 may name it, which
        # frees the slot the job reads) only once that job ends. A last chunk the
        # worker reaches after the abort parks nothing, so no job can follow the drop.
        stage, sender, info, chunk, state_dst = self.parked_stage()
        sends = stage._room_sends[1] = _RoomSends()
        sends.posted = sends.done = 1
        jobs = Queue()
        stage._park_mamba_state(chunk, info, jobs)
        stage._kv_landed(1, 1, self.targets())
        self.flush()
        # A parked state is held in the slot (disagg_hold_mamba), not a job.
        self.assertTrue(stage.room_sends_ended(1))
        self.assertTrue(stage._handle_state_dst(state_dst))
        job = jobs.get_nowait()
        self.assertFalse(stage.room_sends_ended(1))
        sender.abort()
        self.flush()
        self.assertFalse(stage.room_sends_ended(1))
        stage._room_send_done(job)
        self.assertTrue(stage.room_sends_ended(1))
        info.state_deferred = True
        self.assertEqual(stage._park_mamba_state(chunk, info, jobs), ([[7], None], False))
        self.assertEqual(stage._parked_states, {})

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_free_held_mamba"),
        "this tree has no prefill side of SGLANG_PD_MAMBA_STATE_LAST",
    )
    def test_state_last_stage_frees_mamba_slot_at_release_consensus(self):
        # Local release frees the row and KV; the mamba slot waits for the relayed
        # consensus. The choice reads only the flag, so every stage does the same.
        for flag in (False, True):
            for stage in range(self.STAGES):
                with self.subTest(flag=flag, stage=stage):
                    self._check_split_release(flag)

    def _check_split_release(self, flag):
        pool = SimpleNamespace(mamba_allocator=Mock(), enable_mamba_extra_buffer=False)
        req = SimpleNamespace(
            rid="r",
            kv=SimpleNamespace(mamba_pool_idx=torch.tensor(5)),
            pending_bootstrap=False,
            wd_pending=False,
            wd_posted=True,
            finished_reason=None,
            return_routed_experts=False,
            return_logprob=False,
            bootstrap_host="decode",
            cache_request_handle=None,
            disagg_abort_due=False,
            wd_void=False,
            disagg_release_named=False,
            disagg_result_pass=None,
            disagg_held_mamba=None,
            disagg_kv_sender=Mock(kv_mgr=SimpleNamespace(mamba_state_last=flag)),
            time_stats=MagicMock(),
        )
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler.scheduler_stage_metrics = None
        scheduler.req_to_token_pool = pool
        scheduler.tree_cache = MagicMock()
        scheduler.output_streamer = Mock()
        scheduler.req_to_metadata_buffer_idx_allocator = Mock()
        scheduler.disagg_prefill_inflight_queue = [req]
        scheduler._pp_local_release_rounds = 2
        scheduler._pp_local_release_stats = _new_release_stats()
        scheduler._apply_deferred_frees = Mock()
        scheduler._count_local_release = Mock()

        def release(r, cache, checkpoint):
            HybridReqToTokenPool.free_mamba_cache(pool, r)

        with patch(
            "sglang.srt.disaggregation.prefill.release_kv_cache", side_effect=release
        ):
            scheduler._pp_pd_release_named([req])
        self.assertIsNone(req.kv.mamba_pool_idx)
        if not flag:
            pool.mamba_allocator.free.assert_called_once()
            return
        pool.mamba_allocator.free.assert_not_called()
        self.assertEqual([int(i) for i in req.disagg_held_mamba], [5])
        with patch("sglang.srt.disaggregation.prefill.maybe_release_metadata_buffer"):
            scheduler.process_disagg_prefill_inflight_queue(
                pp_consensus_polls=[KVPoll.Success]
            )
        self.assertEqual(
            [int(c.args[0]) for c in pool.mamba_allocator.free.call_args_list], [5]
        )
        self.assertIsNone(req.disagg_held_mamba)
        self.assertEqual(scheduler.disagg_prefill_inflight_queue, [])

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_free_held_mamba"),
        "this tree has no prefill side of SGLANG_PD_MAMBA_STATE_LAST",
    )
    def test_state_last_void_round_keeps_the_parked_state_slot(self):
        # A void external load requeues the request on every stage. A stage that
        # posted its KV still sends its parked state from the first round's slot.
        pool = SimpleNamespace(mamba_allocator=Mock(), enable_mamba_extra_buffer=False)
        req = SimpleNamespace(
            rid="r",
            kv=SimpleNamespace(mamba_pool_idx=torch.tensor(5)),
            wd_posted=True,
            disagg_round=0,
            grammar=None,
            output_ids=[],
            return_logprob=False,
            disagg_held_mamba=None,
            disagg_kv_sender=Mock(kv_mgr=SimpleNamespace(mamba_state_last=True)),
            time_stats=MagicMock(),
            reset_for_retract=Mock(),
            advance_cache_request_handle=Mock(),
            cache_request_handle=None,
        )
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler.req_to_token_pool = pool
        scheduler.tree_cache = MagicMock()
        scheduler.waiting_queue = []
        scheduler.processed_tokens_counter = 0
        scheduler.disagg_prefill_early_sent_rids = set()
        scheduler.disagg_prefill_pending_chunk_rids = set()
        scheduler._wd_stats = {"requeued": 0}
        scheduler._apply_deferred_frees = Mock()

        def release(r, cache, checkpoint):
            HybridReqToTokenPool.free_mamba_cache(pool, r)

        with patch(
            "sglang.srt.disaggregation.prefill.release_kv_cache", side_effect=release
        ):
            scheduler._wd_requeue(req)
            # The new round's slot is held at its own release too.
            req.kv.mamba_pool_idx = torch.tensor(8)
            req.disagg_hold_mamba = True
            HybridReqToTokenPool.free_mamba_cache(pool, req)
            req.disagg_hold_mamba = False
        pool.mamba_allocator.free.assert_not_called()
        self.assertEqual(scheduler.waiting_queue, [req])
        scheduler._free_held_mamba(req)
        self.assertEqual(
            [int(c.args[0]) for c in pool.mamba_allocator.free.call_args_list], [5, 8]
        )


class TestMambaStateLastDecodePool(CustomTestCase):
    """SGLANG_PD_MAMBA_STATE_LAST on the decode pool: rows as today, mamba slots later."""

    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def pool(self, mamba_state_last_extra, extra_buffer=False):
        with patch.object(HybridMambaDecodeReqToTokenPool, "_init_mamba_pool") as init:
            pool = HybridMambaDecodeReqToTokenPool(
                size=24,
                max_context_len=8,
                device="cpu",
                enable_memory_saver=False,
                cache_params=None,
                mamba_layer_ids=[0],
                speculative_num_draft_tokens=4,
                enable_mamba_extra_buffer=extra_buffer,
                pre_alloc_size=16,
                enable_overlap_schedule=True,
                mamba_size=24,
                mamba_state_last_extra=mamba_state_last_extra,
            )
        return pool, init.call_args.kwargs

    def test_pool_sizes_with_flag_off_and_on(self):
        # Rows: running cap + decode extra slots either way; mamba slots: + the
        # flag's extra instead of + decode extra slots.
        for extra, mamba_size in ((None, 24 + 16), (10, 24 + 10), (0, 24)):
            with self.subTest(extra=extra):
                pool, kwargs = self.pool(extra)
                self.assertEqual(pool.available_size(), 24 + 16)
                self.assertEqual(kwargs["mamba_size"], mamba_size)
                self.assertEqual(kwargs["mamba_spec_state_size"], 24 + 16)
        with self.assertRaises(ValueError):
            self.pool(10, extra_buffer=True)

    def test_flag_sets_decode_extra_slots(self):
        for mode, flag, expected in (
            ("decode", False, None),
            ("prefill", True, None),
            ("decode", True, 10),
        ):
            with self.subTest(mode=mode, flag=flag):
                with get_context().override_server_args(
                    disaggregation_mode=mode
                ), envs.SGLANG_PD_MAMBA_STATE_LAST.override(flag):
                    self.assertEqual(decode_mamba_state_last_extra(), expected)

    def bound_pool(self):
        pool = HybridMambaDecodeReqToTokenPool.__new__(HybridMambaDecodeReqToTokenPool)
        ReqToTokenPool.__init__(
            pool, size=4, max_context_len=8, device="cpu", enable_memory_saver=False
        )
        pool._rows_without_mamba = set()
        pool.enable_mamba_extra_buffer = False
        pool.mamba_allocator = Mock()
        pool.mamba_pool = SimpleNamespace(
            replayssm_write_pos=None,
            replayssm_spec_write_pos=None,
            kda_fold_pending=None,
        )
        pool.req_index_to_mamba_index_mapping = torch.zeros(5, dtype=torch.int32)
        req = SimpleNamespace(kv=ReqKvInfo(), disagg_hold_mamba=False)
        self.assertEqual(pool.alloc([req], defer_mamba=True), [4])
        return pool, req

    def test_attach_binds_mamba_to_the_existing_row(self):
        pool, req = self.bound_pool()
        pool.mamba_allocator.alloc.assert_not_called()
        self.assertFalse(req.kv.holds_mamba)
        # Released before its trigger: no slot to free.
        pool.free_mamba_cache(req)
        pool.mamba_allocator.free.assert_not_called()
        # A full pool leaves the row waiting.
        pool.mamba_allocator.alloc.return_value = None
        self.assertFalse(pool.attach_mamba(req))
        self.assertEqual(pool._rows_without_mamba, {4})
        pool.mamba_allocator.alloc.return_value = torch.tensor([6])
        self.assertTrue(pool.attach_mamba(req))
        self.assertEqual(
            (int(req.kv.mamba_pool_idx), req.kv.mamba_needs_clear), (6, True)
        )
        self.assertEqual(int(pool.req_index_to_mamba_index_mapping[4]), 6)
        self.assertEqual(pool._rows_without_mamba, set())
        pool.free_mamba_cache(req)
        self.assertEqual(int(pool.mamba_allocator.free.call_args.args[0]), 6)
        pool.free(req)
        self.assertEqual(pool.available_size(), 4)

    def test_trigger_sends_the_bound_slot_or_waits_for_one(self):
        pool, req = self.bound_pool()
        queue = SimpleNamespace(scheduler=SimpleNamespace(req_to_token_pool=pool))
        receiver = Mock()
        receiver.kv_mgr.kv_args.state_types = [StateType.DSA, StateType.MAMBA]
        decode_req = SimpleNamespace(
            req=req, kv_receiver=receiver, mamba_state_pending=True
        )
        pool.mamba_allocator.alloc.return_value = None
        DecodeTransferQueue._send_state_destinations(queue, decode_req)
        receiver.send_state_destinations.assert_not_called()
        self.assertTrue(decode_req.mamba_state_pending)
        pool.mamba_allocator.alloc.return_value = torch.tensor([6])
        DecodeTransferQueue._send_state_destinations(queue, decode_req)
        self.assertFalse(decode_req.mamba_state_pending)
        (sent,), _ = receiver.send_state_destinations.call_args
        self.assertEqual(sent[0], [])
        self.assertEqual([int(i) for i in sent[1]], [6])

if __name__ == "__main__":
    unittest.main()
