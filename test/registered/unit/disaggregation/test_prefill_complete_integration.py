"""Exercise the allocation policy through production transport and queue methods."""

import itertools
import random
import threading
import time
import unittest
from collections import defaultdict, deque
from contextlib import nullcontext
from itertools import count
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
    CommonKVManager,
    CommonKVReceiver,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.common.headroom import (
    ReleaseRate,
    admission_tokens,
    credit_spend,
    release_forecast,
    split_decode_headroom,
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
)
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import poll_and_all_reduce_state_last
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ReqKvInfo
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
)
from sglang.srt.mem_cache.kv_cache_configurator import decode_mamba_state_last_extra
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, ReqToTokenPool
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
        mgr.decode_headroom_at = {}
        mgr.closing_rooms = ClosingRooms(8) if ip == "decode" else None
        mgr.enable_trace = False
        mgr.enable_staging = False
        mgr.is_dummy_cp_rank = False
        mgr._staging_outstanding = {}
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
            req = SimpleNamespace(
                origin_input_ids=[0] * tokens,
                output_ids=[],
                bootstrap_room=tokens,
                sampling_params=SimpleNamespace(max_new_tokens=0),
            )
            return SimpleNamespace(req=req, waiting_for_input=ready, kv_receiver=None)

        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.queue = [entry(300, True), entry(500, False)]
        queue.num_reserved_decode_tokens = 0
        queue.token_to_kv_pool_allocator = SimpleNamespace(page_size=1)
        queue.req_to_token_pool = SimpleNamespace(available_size=Mock(return_value=3))
        queue.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=Mock(return_value=5)
        )
        publish = Mock(return_value=True)
        queue.kv_manager = SimpleNamespace(
            publish_decode_headroom=publish,
            connection_pool={"p0": []},
            decode_headroom_peers=lambda: {"p0": {}},
            headroom_peer=CommonKVManager.headroom_peer,  # (no receiver: no grant)
        )

        def sent(calls):
            return [c.args[1]["p0"][:2] for c in calls]

        # Only readied rooms wait for an allocation, in tokens and in request slots.
        queue._publish_headroom(1000)
        queue._publish_headroom(1000)
        publish.assert_called_once_with({"p0": {}}, {"p0": (700, 2, ())})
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
            sent(publish.call_args_list[1:]), [(600, 2), (600, 2), (600, 0), (0, 2)]
        )
        # Destinations sent since the last report: reported again, so prefill learns
        # the report counts them; a dropped one is retried.
        queue._headroom_dsts += 1
        publish.return_value = False
        queue._publish_headroom(200)
        publish.return_value = True
        queue._publish_headroom(200)
        queue._publish_headroom(200)
        self.assertEqual(sent(publish.call_args_list[5:]), [(0, 2), (0, 2)])
        # A prefill peer registered since the last report has none from this DP yet: it
        # gets one with the value unchanged.
        queue.kv_manager.connection_pool["p1"] = []
        queue._publish_headroom(200)
        queue._publish_headroom(200)
        self.assertEqual(sent(publish.call_args_list[7:]), [(0, 2)])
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

    def test_ready_at_last_launch_notifies_once_from_last_stage(self):
        for mgr in self.stages:
            mgr.ready_at_admit = mgr.ready_at_last_launch = True
        senders = self.senders()
        receivers = [self.receiver(rank) for rank in range(self.RANKS)]
        self.flush()
        # Admission tells decode nothing: it reserves no row or KV yet.
        for sender in senders:
            sender.mark_admitted()
        self.assertEqual(self.flush(), [])
        self.assertTrue(all(s._prefill_complete_time is None for s in senders))
        # Earlier stages launching the last chunk only start their timers.
        for sender in senders[:-1]:
            sender.mark_prefill_complete()
        self.assertEqual(self.flush(), [])
        # The last stage's launch tells every decode rank, once.
        senders[-1].mark_prefill_complete()
        self.assertEqual(self.flush(), self.ready(range(self.RANKS)))
        senders[-1].mark_prefill_complete()
        self.assertEqual(self.flush(), [])
        self.assertEqual({r.poll() for r in receivers}, {KVPoll.WaitingForInput})
        self.assertEqual({s.poll() for s in senders}, {KVPoll.Bootstrapping})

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

        infos = mgr.decode_headroom_peers()
        # The head of decode's queue reads from the second prefill instance.
        head = CommonKVManager.headroom_peer(
            SimpleNamespace(bootstrap_infos=mgr.connection_pool["p1-dp"])
        )
        self.assertEqual(head, ("prefill", 13))
        credits, short = split_decode_headroom(1001, 5, infos, [(head, 77, 601, 601)])
        self.assertEqual(short, 0)
        with patch.object(
            CommonKVReceiver, "_connect_to_bootstrap_server", side_effect=connect
        ):
            self.assertTrue(mgr.publish_decode_headroom(infos, credits))
        # Split over the two prefill instances, the queued request's prefill with a
        # grant bound to its bootstrap room; the send never waits.
        self.assertEqual(sorted(port for port, _, _ in sent), [10, 13])
        self.assertEqual({flags for _, _, flags in sent}, {zmq.NOBLOCK})
        msg = next(m for port, m, _ in sent if port == 10)
        self.assertEqual(msg, [b"HEADROOM", b"decode:20", b"200", b"1", b"2"])
        grant = next(m for port, m, _ in sent if port == 13)
        self.assertEqual(grant[2:], [b"200", b"1", b"2", b"77", b"601"])
        # The first stage keeps the latest report per decode DP.
        for mgr_stage in self.stages:
            mgr_stage.decode_headroom, mgr_stage.decode_headroom_at = {}, {}
        self.stages[0]._handle_bootstrap_message(msg)
        self.assertEqual(self.stages[0].decode_headroom, {b"decode:20": (1, 200, 2)})
        self.stages[0]._handle_bootstrap_message(grant)
        self.assertEqual(
            self.stages[0].decode_headroom, {b"decode:20": (1, 200, 2, 77, 601)}
        )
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
            self.assertFalse(mgr.publish_decode_headroom(infos, credits))
        # Only each decode DP's first rank reports.
        mgr.attn_cp_rank = 1
        self.assertEqual(mgr.decode_headroom_peers(), {})
        with patch.object(CommonKVReceiver, "_connect_to_bootstrap_server") as conn:
            self.assertTrue(mgr.publish_decode_headroom({}, {}))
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
            pp_rank=0,
        )
        queue.bind_destinations = MethodType(PrefillBootstrapQueue.bind_destinations, queue)
        now = time.monotonic()
        parked = SimpleNamespace(
            pending_bootstrap=True,
            disagg_kv_sender=Mock(),
            metadata_buffer_index=8,
            time_stats=Mock(),
            disagg_parked_at=time.perf_counter() - 2,
            # (admitted 3 s ago on its bound grant, from report 41, 10 ms old then)
            disagg_headroom_charge=(now - 3, 41, now - 3.01, True),
            rid="r",
            bootstrap_room=5,
            disagg_dst_dp="decode:20",
            origin_input_ids=[0] * 9,
        )
        with self.assertLogs("sglang.srt.disaggregation.prefill", "INFO") as logs:
            self.assertTrue(queue.bind_destinations(parked))
            self.assertTrue(queue.bind_destinations(parked))
        self.assertEqual(queue.park_waits, [0, 0, 0, 1, 0, 0])
        self.assertGreaterEqual(queue.park_wait_sum, 2)
        # One line per admission, at its destinations.
        [line] = logs.output
        self.assertIn("room 5 decode DP decode:20 need 9 tokens, bound grant", line)
        self.assertIn("report seq 41, 10.0 ms old at admission", line)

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
                scheduler._settle_early_sent_last_chunk = Mock(return_value=False)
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
            metadata_buffer_index=0,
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
                decode_headroom_at={},
                decode_headroom_stamps={},
                deferred_bootstrap=DeferredBootstrap(8),
            ),
        )

    def _admit_stage(self, kv_manager=None, waiting=()):
        stage = SchedulerDisaggregationPrefillMixin()
        stage._pp_admit_replaying = False  # harness only: SchedulerPPMixin class default on the Rhea overlay (owner-late)
        stage._pp_headroom_gate = True
        stage.disagg_prefill_bootstrap_queue = self._admit_queue()
        if kv_manager is not None:
            kv_manager.decode_headroom_stamps = {}
            kv_manager.decode_headroom_at = {}
            stage.disagg_prefill_bootstrap_queue.kv_manager = kv_manager
        stage.waiting_queue = [self._admit_req(rid, **fields) for rid, fields in waiting]
        return stage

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
                credit_spend(room, req.bootstrap_room, admission_tokens(req))
        return admitted, left

    # SGLANG_PD_DECODE_HEADROOM split (common/headroom.py): one decode DP, several prefills.
    def _split_rig(self, peers, rows=64, page=1, reserve=0):
        """A decode DP's prealloc queue that publishes to ``peers`` (its first stages)
        and one prefill stage per peer that admits against what it was sent. By default
        a request's need at decode is its length (no page rounding, no reserve)."""
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.queue = []
        queue.num_reserved_decode_tokens = reserve
        queue.token_to_kv_pool_allocator = SimpleNamespace(page_size=page)
        queue.req_to_token_pool = SimpleNamespace(available_size=lambda: rows)
        queue.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=lambda: rows
        )
        infos = {(p, 0): {} for p in peers}
        stages = {p: self._admit_stage() for p in peers}
        self._rooms = count(1000)

        def publish(infos, credits):  # (what each prefill's first stage keeps)
            for (p, _), (even, each, bound) in credits.items():
                grants = tuple(x for pair in bound for x in pair)
                stages[p]._decode_credits = {"d": (even, each) + grants}
                stages[p]._decode_dp_holds = defaultdict(int)
            return True

        queue.kv_manager = SimpleNamespace(
            publish_decode_headroom=publish,
            connection_pool={p: [] for p in peers},
            decode_headroom_peers=lambda: infos,
            headroom_peer=CommonKVManager.headroom_peer,
        )
        return queue, stages

    def _split_req(self, queue, stage, peer, rid, tokens, output=0, max_new_tokens=0):
        """A request routed to ``peer``'s prefill and the decode DP: queued at both.
        With ``output`` tokens it is a retracted request prefilled again: decode keeps
        its prompt and output, its prefill gets both as the prompt."""
        req = self._admit_req(
            rid,
            origin_input_ids=[0] * (tokens + output),
            disagg_dst_dp="d",
            bootstrap_room=next(self._rooms),
        )
        rcv = SimpleNamespace(
            bootstrap_infos=[{"rank_ip": peer, "rank_port": 0, "pp_rank": 0}]
        )
        dreq = SimpleNamespace(
            origin_input_ids=[0] * tokens,
            output_ids=[0] * output,
            pd_rebootstrap_in_progress=output > 0,
            bootstrap_room=req.bootstrap_room,
            sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
        )
        queue.queue.append(
            SimpleNamespace(req=dreq, waiting_for_input=False, kv_receiver=rcv)
        )
        stage.waiting_queue.append(req)
        return req

    def _split_pass(self, queue, stages, free, retractable=0):
        """Decode publishes from ``free`` allocatable tokens, each prefill admits (its
        admitted requests wait in admit_inflight). Returns the admitted rids."""
        queue._publish_headroom(free, retractable)
        admitted = []
        for stage in stages.values():
            stage.waiting_queue.sort(key=lambda r: len(r.origin_input_ids))  # (SPF)
            rids, _ = self._admit_pass(stage)
            for req in [r for r in stage.waiting_queue if r.rid in rids]:
                stage.waiting_queue.remove(req)
                req.disagg_admit_noted = True
                stage.disagg_prefill_bootstrap_queue.admit_inflight.append(req)
            admitted += rids
        return admitted

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_decode_room"),
        "this tree has no per-DP decode credit (P overlay)",
    )
    def test_decode_headroom_grant_admits_a_head_between_share_and_headroom(self):
        """LHR 1326114.34 (5 prefills): a decode DP published 3,254,784 // 5 = 650,956
        tokens to each, its queue head needed 670,945, and decode, seeing it fit its free
        pages, freed none: no prefill ever admitted it. Its prefill now gets a grant
        bound to it, the others share the rest; past the headroom, the shortfall is
        what decode must free while the headroom is held for it."""
        peers = [f"p{i}" for i in range(5)]
        queue, stages = self._split_rig(peers)
        head = self._split_req(queue, stages["p2"], "p2", "head", 700)
        self._split_req(queue, stages["p0"], "p0", "next", 650)
        # The even split alone (what each prefill got before): 1000 // 5 < 700 <= 1000.
        old, _ = split_decode_headroom(1000, 64, [(p, 0) for p in peers], [])
        self.assertEqual({c[0] for c in old.values()}, {200})
        self.assertEqual(self._split_pass(queue, stages, 1000), ["head"])
        self.assertEqual(queue.headroom_shortfall, 0)
        self.assertEqual(
            stages["p2"]._decode_credits["d"], (60, 13, head.bootstrap_room, 700)
        )
        self.assertEqual(stages["p0"]._decode_credits["d"], (60, 13))
        # Decode sees it ready: the next request is the head, past the headroom left.
        queue.queue[0].waiting_for_input = True
        self.assertEqual(self._split_pass(queue, stages, 1000), [])
        self.assertEqual(queue.headroom_shortfall, 650 - 300)
        self.assertEqual(stages["p1"]._decode_credits["d"], (0, 13))  # (held for it)
        # Decode frees that much (Atrium's keeper asks for it): admitted.
        self.assertEqual(self._split_pass(queue, stages, 1000 + 350), ["next"])
        self.assertEqual(queue.headroom_shortfall, 0)

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_decode_room"),
        "this tree has no per-DP decode credit (P overlay)",
    )
    def test_decode_headroom_head_grant_is_spent_only_by_the_head(self):
        """The head's prefill keeps getting smaller requests for the same decode DP and
        admits shortest first. The big one's grant is bound to its bootstrap room, so
        the small ones spend only the even share and it is admitted in the first pass;
        a grant any request of that prefill could spend would go to the small ones."""
        queue, stages = self._split_rig(["p0", "p1"])
        free, admitted = 1000, []
        self._split_req(queue, stages["p0"], "p0", "big", 600)
        for t in range(6):
            for j in range(3):  # three more small ones each pass
                self._split_req(queue, stages["p0"], "p0", f"s{t}.{j}", 100)
            got = self._split_pass(queue, stages, free)
            admitted.append(got)
            # Decode sees this pass's admissions ready and allocates them; small ones end.
            for e in list(queue.queue):
                rid = next(
                    (
                        r.rid
                        for r in stages[
                            "p0"
                        ].disagg_prefill_bootstrap_queue.admit_inflight
                        if r.bootstrap_room == e.req.bootstrap_room
                    ),
                    None,
                )
                if rid in got:
                    queue.queue.remove(e)
                    free -= len(e.req.origin_input_ids) * (rid == "big")
            for r in stages["p0"].disagg_prefill_bootstrap_queue.admit_inflight:
                r.disagg_headroom_counted = True
        # The small ones, which the even share admits, got it: (1000 - 600) // 2 = 200.
        self.assertEqual(sorted(admitted[0]), ["big", "s0.0", "s0.1"])

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_decode_room"),
        "this tree has no per-DP decode credit (P overlay)",
    )
    def test_decode_headroom_credits_and_admitted_stay_within_free(self):
        """The head moves from prefill to prefill while admitted requests land late:
        decode hears of an admission (readiness at admit) before its next report and
        allocates it only some passes later, when it fits. After every pass, what the
        prefills may still admit plus what was admitted and is not allocated stays
        within decode's free tokens (the report subtracts the readied fill), a grant
        goes to one prefill only, and with the keeper freeing each shortfall every
        request gets in."""
        peers = ["p0", "p1", "p2"]
        queue, stages = self._split_rig(peers)
        sizes = [500, 120, 700, 90, 400, 650, 300, 80, 560, 200, 610, 150]
        reqs = {}
        for i, n in enumerate(sizes):
            p = peers[(i * 7) % 3]
            reqs[f"r{i}"] = self._split_req(queue, stages[p], p, f"r{i}", n)
        by_room = {r.bootstrap_room: rid for rid, r in reqs.items()}
        free, lands, heads = 1200, {}, []  # (heads: prefills given a grant)
        for t in range(60):
            for e in [e for e in queue.queue if e.waiting_for_input]:
                rid = by_room[e.req.bootstrap_room]
                if (
                    lands.setdefault(rid, t + int(rid[1:]) % 4) <= t
                    and len(e.req.origin_input_ids) <= free
                ):  # (allocated: its pages leave the free count)
                    queue.queue.remove(e)
                    free -= len(e.req.origin_input_ids)
                    reqs[rid].disagg_headroom_counted = True
            for rid in self._split_pass(queue, stages, free):
                entry = next(
                    e
                    for e in queue.queue
                    if e.req.bootstrap_room == reqs[rid].bootstrap_room
                )
                entry.waiting_for_input = True  # (decode hears of it before reporting)
            may, bound = 0, []
            for p, stage in stages.items():
                left = stage._pp_pd_decode_left()["d"]
                may += max(0, left[0])
                waiting = {r.bootstrap_room for r in stage.waiting_queue}
                for room, grant in (left[2] if len(left) > 2 else {}).items():
                    may += grant if room in waiting else 0
                    bound.append(room)
                    heads.append(p)
            pending = sum(
                len(e.req.origin_input_ids) for e in queue.queue if e.waiting_for_input
            )
            self.assertLessEqual(may + pending, free, t)
            self.assertEqual(len(bound), len(set(bound)), t)
            if t % 6 == 5:  # running requests end
                free += 300
            free += (
                queue.headroom_shortfall
            )  # (Atrium's keeper frees what the head lacks)
        self.assertEqual(queue.queue, [])
        self.assertEqual(set(heads), set(peers))

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_decode_room"),
        "this tree has no per-DP decode credit (P overlay)",
    )
    def test_decode_headroom_keeps_each_prefills_order_when_slots_are_scarce(self):
        """Review F1 (10N, 3 prefills): with D's request slots nearly full, binding
        them to D's first requests turned each prefill's shortest-first order into
        D's arrival order (modelled TTFT p50 0.8 -> 18 s). Requests the even share
        admits get no grant: the prefill admits them in its own order."""
        peers = ["p0", "p1", "p2"]
        queue, stages = self._split_rig(peers, rows=2)
        for rid, tokens in (("a", 300), ("b", 100), ("c", 200)):
            self._split_req(queue, stages["p0"], "p0", rid, tokens)
        self.assertEqual(self._split_pass(queue, stages, 1000), ["b"])
        self.assertEqual(stages["p0"]._decode_credits["d"], (333, 1))
        # One the even share cannot admit still gets its grant.
        big = self._split_req(queue, stages["p1"], "p1", "big", 900)
        queue.queue.insert(0, queue.queue.pop())
        self._split_pass(queue, stages, 1000)
        grants = stages["p1"]._decode_credits["d"][2:]
        self.assertEqual(grants, (big.bootstrap_room, 900))

    # SGLANG_PD_DECODE_CREDIT_SOL (C1): decode's credit counts what SOL says.
    def _sol_rig(self, peers, keeper=None, clock=None, rows=64):
        """_split_rig with C1 on at decode, its keeper (if any) on the scheduler; the
        release rate shares it publishes land in ``rates``."""
        queue, stages = self._split_rig(peers, rows)
        queue.release_rate = ReleaseRate(clock or (lambda: 0.0))
        queue.scheduler = SimpleNamespace(_atrium_keeper=keeper)
        publish, rates = queue.kv_manager.publish_decode_headroom, []

        def publish_sol(infos, credits, rate=None):
            rates.append(rate)
            return publish(infos, credits)

        queue.kv_manager.publish_decode_headroom = publish_sol
        return queue, stages, rates

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_note_lead"),
        "this tree has no decode credit forecast (P overlay)",
    )
    def test_decode_credit_sol_adds_secondary_and_demoting_pages_only(self):
        """The keeper's secondary copies and only copies being demoted count as free; its
        other only copies never do. The head's shortfall, what the keeper frees, stays
        what the free pages lack."""
        keeper = SimpleNamespace(headroom_credit=lambda: (300, 200), held_tokens=50_000)
        queue, stages, _ = self._sol_rig(["p0"], keeper)
        stage = stages["p0"]
        self._split_req(queue, stage, "p0", "head", 1400)
        self.assertEqual(self._split_pass(queue, stages, 1000), ["head"])
        self.assertEqual(stage._decode_credits["d"], (1500, 64))
        self.assertEqual(queue.headroom_shortfall, 400)
        queue.queue.clear()  # (decode allocated it)
        queue._publish_headroom(1000)
        self.assertEqual(stage._decode_credits["d"], (1500, 64))
        # No keeper, or one without the attribute: free pages only.
        for scheduler in (SimpleNamespace(), SimpleNamespace(_atrium_keeper=object())):
            queue.scheduler = scheduler
            queue._publish_headroom(1000)
            self.assertEqual(stage._decode_credits["d"], (1000, 64))
        # Switch off: as before, keeper or not.
        queue.release_rate = None
        queue.scheduler = SimpleNamespace(_atrium_keeper=keeper)
        queue._publish_headroom(900)
        self.assertEqual(stage._decode_credits["d"], (900, 64))

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_note_lead"),
        "this tree has no decode credit forecast (P overlay)",
    )
    def test_decode_credit_sol_counts_a_committed_request_once_until_decode_allocates(
        self,
    ):
        """RSP1A: a request ready at decode with no pages was subtracted by decode's report
        and again by its prefill's admitted count. Under C1 only the prefill counts it,
        from admission until a report sent after decode allocated it; from then on
        decode's free pages do."""
        for sol in (False, True):
            queue, stages, _ = self._sol_rig(["p0"])
            if not sol:
                queue.release_rate = None
            stage = stages["p0"]
            r = self._split_req(queue, stage, "p0", "r", 300)
            [entry] = queue.queue

            def charged(free):  # (tokens, slots) r takes from what prefill may still admit
                queue._publish_headroom(free)
                left = stage._pp_pd_decode_left()["d"]
                return 1000 - left[0], 64 - left[1]

            self.assertEqual(self._split_pass(queue, stages, 1000), ["r"])
            self.assertEqual(charged(1000), (300, 1), sol)  # decode not told yet
            entry.waiting_for_input = True  # ready at decode, no pages yet
            self.assertEqual(charged(1000), (300, 1) if sol else (600, 2), sol)
            # Decode allocates r (its pages and its row) and reports after its
            # destinations: the report counts r.
            queue.queue.remove(entry)
            queue.req_to_token_pool.available_size = lambda: 63
            r.disagg_headroom_counted = True
            self.assertEqual(charged(700), (300, 1), sol)

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_note_lead"),
        "this tree has no decode credit forecast (P overlay)",
    )
    def test_decode_credit_sol_forecast_needs_readiness_at_the_last_launch(self):
        """C1 review F4: L is measured to the last stage's launch, so without
        SGLANG_PP_PD_READY_AT_LAST_LAUNCH the forecast is off (and said so at startup)."""
        for last_launch in (False, True):
            p = SchedulerDisaggregationPrefillMixin()
            p._pp_pd_early_send_enabled = lambda: True
            p.tree_cache = SimpleNamespace(defer_device_frees=None)
            mgr = MooncakeKVManager.__new__(MooncakeKVManager)
            mgr.decode_headroom_stamps = None
            p.disagg_prefill_bootstrap_queue = SimpleNamespace(kv_manager=mgr)
            with envs.SGLANG_PP_PD_READY_AT_ADMIT.override(
                True
            ), envs.SGLANG_PD_DECODE_HEADROOM.override(
                True
            ), envs.SGLANG_PD_DECODE_CREDIT_SOL.override(
                True
            ), envs.SGLANG_PP_PD_READY_AT_LAST_LAUNCH.override(
                last_launch
            ), self.assertLogs(
                "sglang.srt.disaggregation.prefill", "INFO"
            ) as logs:
                self.assertTrue(p._pp_pd_init_ready_at_admit(release_relay=True))
            self.assertTrue(p._pp_headroom_gate)
            self.assertEqual(p._pp_credit_sol, last_launch)
            text = "\n".join(logs.output)
            self.assertIn(f"(SGLANG_PD_DECODE_CREDIT_SOL): {last_launch}.", text)
            self.assertEqual("no release forecast" in text, not last_launch)

    def test_decode_credit_sol_counts_tokens_where_pages_return_and_slots_at_finish(
        self,
    ):
        """C1 review F1: decode's release rate counts KV tokens where pages go back to the
        allocator's free list, so a page the keeper keeps at a finish counts once, when its
        drop frees it; a flush and a retraction's frees are no capacity. Requests count
        where they finish (the slot frees even when the keeper keeps the pages)."""
        from sglang.srt.managers.scheduler_components import batch_result_processor
        from sglang.srt.managers.scheduler_components.batch_result_processor import (
            SchedulerBatchResultProcessor,
        )
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

        alloc = PagedTokenToKVPoolAllocator(
            64, 4, torch.int64, "cpu", kvcache=None, need_sort=True
        )
        rate = ReleaseRate(lambda: 0.0)
        alloc.on_free = rate.free
        a, b = alloc.alloc(12), alloc.alloc(8)  # (3 and 2 pages of 4 tokens)
        self.assertEqual(rate.win_tokens, 0)
        held = []

        def release(req, tree_cache, checkpoint):  # (the keeper keeps the first 2 pages)
            tail = req.kv_indices[8:]
            held.append(torch.unique(req.kv_indices[:8] // 4))
            alloc.free(tail)

        proc = SimpleNamespace(
            release_rate=rate,
            tree_cache=None,
            draft_worker=None,
            hisparse_coordinator=None,
            disaggregation_mode=batch_result_processor.DisaggregationMode.DECODE,
            token_to_kv_pool_allocator=alloc,
            output_streamer=SimpleNamespace(stream_output=lambda *a: None),
        )
        for name in ("_mamba_can_cache_finished_req",):
            setattr(proc, name, lambda *a, **k: True)
        for name in (
            "_mamba_prefix_cache_update",
            "_maybe_collect_routed_experts",
            "_maybe_collect_indexer_topk",
            "_prepare_kv_cache_release",
            "_maybe_collect_customized_info",
        ):
            setattr(proc, name, lambda *a, **k: None)

        def req(idx, done):
            return SimpleNamespace(
                kv_indices=idx,
                finished=lambda: done,
                update_finish_state=lambda: None,
                multimodal_inputs=None,
                mamba_lazy_checkpoint=True,
                time_stats=MagicMock(),
            )

        batch = SimpleNamespace(mamba_track_mask_cpu=None, reqs=[], return_logprob=False)
        with patch.object(batch_result_processor, "release_kv_cache", release):
            finish = SchedulerBatchResultProcessor._handle_finish_state_updated_req
            finish(proc, req(a, False), batch, None, 0, None)  # (still running)
            self.assertEqual((rate.win_tokens, rate.rate()[1]), (0, 0.0))
            finish(proc, req(a, True), batch, None, 0, None)
            # The tail page is free now; the 2 kept pages are not; one request ended.
            self.assertEqual(rate.win_tokens, 4)
            self.assertAlmostEqual(rate.rate()[1], 1 / 10)
            # A request that ends on arrival (prebuilt) counts the same way.
            batch.reqs = [req(b, True)]
            SchedulerBatchResultProcessor.process_batch_result_prebuilt(proc, batch)
        self.assertEqual(rate.win_tokens, 4)  # (b's 8 tokens: both its pages kept)
        self.assertAlmostEqual(rate.rate()[1], 2 / 10)
        # The keeper's drop (its PagePool frees page ids): counted then, once.
        alloc.free_page_ids(held[0])
        self.assertEqual(rate.win_tokens, 12)
        # Frees grouped in one step count once, when they reach the free list.
        alloc.free_group_begin()
        alloc.free(b[:4])
        alloc.free_page_ids(held[1][1:])
        self.assertEqual(rate.win_tokens, 12)
        alloc.free_group_end()
        self.assertEqual(rate.win_tokens, 20)
        self.assertEqual(alloc.available_size(), 64)  # (every page back, each once)
        self.assertAlmostEqual(rate.rate()[0], 20 / 10)
        # A flush clears the allocator without a free: not counted.
        alloc.clear()
        self.assertEqual(rate.win_tokens, 20)
        # A retraction's frees are taken back (its requests take the pages to resume).
        c = alloc.alloc(16)
        before = alloc.available_size()
        alloc.free(c)
        rate.free(-(alloc.available_size() - before))
        self.assertEqual(rate.win_tokens, 20)
        self.assertAlmostEqual(rate.rate()[0], 20 / 10)
        # Switch off: no callback, nothing counted.
        alloc.on_free = None
        alloc.free(alloc.alloc(4))
        self.assertEqual(rate.win_tokens, 20)

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_note_lead"),
        "this tree has no decode credit forecast (P overlay)",
    )
    def test_decode_credit_sol_release_rate_rides_the_frame_and_old_frames_read_zero(
        self,
    ):
        """Decode's release rate, updated where requests finish, goes to each prefill as
        its share in the same headroom frame (version 2); PP0 adds share x L to the
        credit it relays, L its own admission-to-readiness time. A version-1 frame
        reads as rate 0: no forecast."""
        from sglang.srt.managers.io_struct import DecodeHeadroomReq

        now = [0.0]
        rate = ReleaseRate(lambda: now[0])
        for _ in range(10):
            rate.free(1000)
            rate.finish()
        tokens_s, reqs_s = rate.rate()  # (10 x 1000 tokens / tau 10 s)
        self.assertAlmostEqual(tokens_s, 1000.0)
        self.assertAlmostEqual(reqs_s, 1.0)
        now[0] = 10.0
        self.assertAlmostEqual(rate.rate()[0], 1000 / np.e)
        now[0] = 60.0
        self.assertEqual(rate.minute(), (0.0, 10_000 / 60))  # (predicted, freed)
        self.assertIsNone(rate.minute())
        # Decode publishes each prefill's share.
        queue, stages, rates = self._sol_rig(["p0", "p1"], clock=lambda: 0.0)
        for _ in range(10):
            queue.release_rate.free(1000)
            queue.release_rate.finish()
        queue._publish_headroom(1000)
        self.assertEqual(rates, [(500, 500)])
        # The frame: version 2 carries the share between slots and the grants.
        mgr = self.ranks[0]
        mgr.attn_tp_rank = mgr.attn_cp_rank = 0
        mgr.connection_lock = threading.Lock()
        mgr.connection_pool = {"p0": [{"rank_ip": "prefill", "rank_port": 10, "pp_rank": 0}]}
        sent = []
        sock = SimpleNamespace(send_multipart=lambda msg, flags=0: sent.append(msg))
        infos = mgr.decode_headroom_peers()
        credits, _ = split_decode_headroom(300, 2, infos, [])
        with patch.object(
            CommonKVReceiver,
            "_connect_to_bootstrap_server",
            return_value=(sock, threading.Lock()),
        ):
            mgr.publish_decode_headroom(infos, credits, (1500, 600))
        self.assertEqual(
            sent, [[b"HEADROOM2", b"decode:20", b"300", b"1", b"2", b"1500", b"600"]]
        )
        pp0 = self.stages[0]
        pp0.decode_headroom, pp0.decode_headroom_at, pp0.decode_release_rate = {}, {}, {}
        pp0._handle_bootstrap_message(sent[0] + [b"77", b"100"])
        self.assertEqual(pp0.decode_headroom, {b"decode:20": (1, 300, 2, 77, 100)})
        self.assertEqual(pp0.decode_release_rate, {b"decode:20": (1500, 600)})
        # PP0 relays credit + share x L: L 2 s -> 3000 tokens, 1.2 -> 1 request.
        first = SchedulerDisaggregationPrefillMixin()
        first.waiting_queue = []
        first.disagg_prefill_bootstrap_queue = self._admit_queue(pp0.decode_headroom)
        first.disagg_prefill_bootstrap_queue.kv_manager.decode_release_rate = (
            pp0.decode_release_rate
        )
        first._pp_credit_sol, first._pp_lead_s = True, 2.0
        [snapshot] = first._pp_pd_headroom_snapshot()
        self.assertEqual(snapshot.credits, {"decode:20": (3300, 3, 77, 100)})
        self.assertEqual(release_forecast((1500, 600), 2.0), (3000, 1))
        # Every stage admits against the relayed number, not its own L.
        stage = self._admit_stage()
        stage._pp_lead_s = 99.0
        stage.handle_decode_headroom(snapshot)
        self.assertEqual(stage._pp_pd_decode_left()["decode:20"][:2], [3300, 3])
        # A version-1 frame: rate 0, the credit as decode sent it.
        pp0._handle_bootstrap_message([b"HEADROOM", b"decode:20", b"40", b"2", b"1"])
        self.assertEqual(pp0.decode_release_rate, {b"decode:20": (0, 0)})
        [snapshot] = first._pp_pd_headroom_snapshot()
        self.assertEqual(snapshot.credits, {"decode:20": (40, 1)})
        # Switch off at PP0: no forecast, whatever the rate.
        pp0._handle_bootstrap_message(sent[0][:3] + [b"3"] + sent[0][4:])
        first._pp_credit_sol = False
        [snapshot] = first._pp_pd_headroom_snapshot()
        self.assertEqual(snapshot.credits, {"decode:20": (300, 2)})
        self.assertIsInstance(snapshot, DecodeHeadroomReq)
        # L at a result on PP0: (pp - 1) / pp of launch-to-result after PP0's launch.
        first._pp_credit_sol, first._pp_lead_s, first._pp_lead_frac = True, None, 2 / 3
        first.pp_group = SimpleNamespace(is_first_rank=True)
        req = SimpleNamespace(
            disagg_admitted_at=10.0, disagg_launched_at=11.0, disagg_lead_forecast=None
        )
        with patch("sglang.srt.disaggregation.prefill.time") as clock:
            clock.monotonic.return_value = 11.9
            first._pp_pd_note_lead(req)
            first._pp_pd_note_lead(req)  # (once per request)
        self.assertAlmostEqual(first._pp_lead_s, 1.6)
        self.assertEqual(first._pp_lead_stats[0], 1)

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_note_lead"),
        "this tree has no decode credit forecast (P overlay)",
    )
    def test_decode_credit_sol_keeps_the_captured_stall_admitted_in_pass_one(self):
        """dhead (LHR 1326114.34, 5 prefills): the 8 requests stuck in free/5 < L <= free
        on three decode DPs, in every decode queue order: all admitted in the first pass
        under the F1 split with C1 on."""
        peers = [f"w{i}" for i in range(5)]
        stall = {
            3_254_784: [("w0", 796_217), ("w1", 670_945), ("w1", 711_779)],
            3_434_752: [("w0", 807_852), ("w3", 748_098)],
            2_801_920: [("w2", 667_178), ("w3", 822_753), ("w4", 821_802)],
        }
        for free, reqs in stall.items():
            for order in itertools.permutations(reqs):
                queue, stages, _ = self._sol_rig(peers)
                for i, (peer, tokens) in enumerate(order):
                    self._split_req(queue, stages[peer], peer, f"s{i}", tokens)
                got = self._split_pass(queue, stages, free)
                self.assertEqual(sorted(got), [f"s{i}" for i in range(len(order))])

    def _sol_drain(self, seed, dps=("d0", "d1"), peers=("p0", "p1", "p2")):
        """C1 + C2 closed loop, no keeper. Every decode DP starts full of running requests,
        every prefill's pool full of admitted requests parked ready at decode with no
        pages, more waiting. Each 100 ms step: running requests end (the release rate
        sees them), decode allocates its ready ones in queue order while they fit and
        reports (real _publish_headroom); PP0 relays credit + forecast (real snapshot) and
        admits shortest first against it, only into its own free pool; a request is ready
        at decode L later. Returns the step it emptied at, or None."""
        rnd, now, dt = random.Random(seed), [0.0], 0.1
        pool, ppool, rows = 4000, rnd.choice([1500, 3000]), rnd.choice([6, 24])
        lead = rnd.choice([0.0, 0.2, 0.5, 1.0, 2.0])
        rooms, seq = count(1), {dp: 0 for dp in dps}
        stages = {p: self._admit_stage() for p in peers}
        dq, free, running = {}, {}, {}
        pfree, ready_at = {p: ppool for p in peers}, {}

        for st in stages.values():
            st._pp_credit_sol, st._pp_lead_s = True, lead or None
            st._pp_admit_stats_logged = time.monotonic()
            st.disagg_prefill_bootstrap_queue.kv_manager.decode_release_rate = {}

        def publish(dp):
            def send(infos, credits, rate=None):
                seq[dp] += 1
                for (p, _), (even, each, bound) in credits.items():
                    km = stages[p].disagg_prefill_bootstrap_queue.kv_manager
                    grants = tuple(x for pair in bound for x in pair)
                    km.decode_headroom[dp.encode()] = (seq[dp], even, each) + grants
                    km.decode_release_rate[dp.encode()] = rate
                return True

            return send

        for dp in dps:
            q = DecodePreallocQueue.__new__(DecodePreallocQueue)
            q.queue, q.scheduler = [], SimpleNamespace()
            q.num_reserved_decode_tokens = 0  # (need = length, as _split_rig)
            q.token_to_kv_pool_allocator = SimpleNamespace(page_size=1)
            q.release_rate = ReleaseRate(lambda: now[0])
            q.req_to_token_pool = q.req_to_metadata_buffer_idx_allocator = (
                SimpleNamespace(available_size=lambda dp=dp: rows - len(running[dp]))
            )
            infos = {(p, 0): {} for p in peers}
            q.kv_manager = SimpleNamespace(
                publish_decode_headroom=publish(dp),
                connection_pool={p: [] for p in peers},
                decode_headroom_peers=lambda infos=infos: infos,
                headroom_peer=CommonKVManager.headroom_peer,
            )
            dq[dp], free[dp], running[dp] = q, pool, []
            while len(running[dp]) < rows and free[dp] >= 300:  # (full)
                n = rnd.randint(300, min(free[dp], 1500))
                free[dp] -= n
                running[dp].append((rnd.randint(1, 30), n))

        def new(p, parked):
            dp, n = rnd.choice(dps), rnd.randint(50, 1500)
            req = self._admit_req(
                f"r{seed}.{len(ready_at)}.{p}.{n}",
                origin_input_ids=[0] * n,
                disagg_dst_dp=dp,
                bootstrap_room=next(rooms),
            )
            entry = SimpleNamespace(
                req=SimpleNamespace(
                    origin_input_ids=req.origin_input_ids,
                    output_ids=[],
                    bootstrap_room=req.bootstrap_room,
                    sampling_params=SimpleNamespace(max_new_tokens=0),
                ),
                waiting_for_input=parked,
                kv_receiver=SimpleNamespace(
                    bootstrap_infos=[{"rank_ip": p, "rank_port": 0, "pp_rank": 0}]
                ),
                preq=req,
                peer=p,
            )
            dq[dp].queue.append(entry)
            ready_at[req.rid] = (entry, None)
            if parked:  # (admitted before the first report: in its admitted count)
                stages[p]._pp_pd_note_admitted(SimpleNamespace(reqs=[req]))
                pfree[p] -= n
            else:
                stages[p].waiting_queue.append(req)

        for p in peers:
            while pfree[p] >= 1500:
                new(p, parked=True)
            for _ in range(rnd.randint(5, 15)):
                new(p, parked=False)
        for t in range(5000):
            now[0] = t * dt
            for dp, q in dq.items():
                for x in [x for x in running[dp] if x[0] <= t]:
                    running[dp].remove(x)
                    free[dp] += x[1]
                    q.release_rate.free(x[1])
                    q.release_rate.finish()
                for e in [e for e in q.queue if e.waiting_for_input]:
                    n = len(e.req.origin_input_ids)
                    if n > free[dp] or len(running[dp]) >= rows:
                        break
                    free[dp] -= n
                    q.queue.remove(e)
                    running[dp].append((t + rnd.randint(1, 30), n))
                    pfree[e.peer] += n  # (its KV moved: prefill's pages free)
                    km = stages[e.peer].disagg_prefill_bootstrap_queue.kv_manager
                    stamps = km.decode_headroom_stamps.get(e.req.bootstrap_room)
                    if stamps is not None:  # (as _stamp_decode_headroom)
                        key = dp.encode()
                        stamps[key] = km.decode_headroom.get(key, (0, 0, 0))[0]
                q._publish_headroom(free[dp])
            for p, st in stages.items():
                for snapshot in st._pp_pd_headroom_snapshot():
                    st.handle_decode_headroom(snapshot)
                if st._decode_credits is None:
                    continue
                left, admitted = st._pp_pd_decode_left(), []
                for req in sorted(st.waiting_queue, key=lambda r: len(r.origin_input_ids)):
                    n = admission_tokens(req)
                    if n > pfree[p]:
                        continue  # (its own pages: prefill's native back-pressure)
                    room = st._pp_pd_decode_room(req, left)
                    if room is None:
                        continue
                    credit_spend(room, req.bootstrap_room, n)
                    pfree[p] -= n
                    admitted.append(req)
                for req in admitted:
                    st.waiting_queue.remove(req)
                    entry = ready_at[req.rid][0]
                    ready_at[req.rid] = (entry, t + round(lead / dt))
                st._pp_pd_note_admitted(SimpleNamespace(reqs=admitted))
            for entry, at in ready_at.values():
                if at is not None and at <= t:
                    entry.waiting_for_input = True
            if not any(q.queue for q in dq.values()) and not any(running.values()):
                self.assertFalse(any(st.waiting_queue for st in stages.values()))
                self.assertEqual(pfree, {p: ppool for p in peers})
                return t
        return None

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_note_lead"),
        "this tree has no decode credit forecast (P overlay)",
    )
    def test_decode_credit_sol_drains_full_decode_dps_and_a_full_prefill_pool(self):
        """All decode DPs full, every prefill's pool full, no keeper: the system always
        empties (100 seeds)."""
        for seed in range(100):
            self.assertIsNotNone(self._sol_drain(seed), seed)

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_decode_room"),
        "this tree has no per-DP decode credit (P overlay)",
    )
    def test_decode_headroom_grants_a_re_prefill_what_its_prefill_charges(self):
        """Review F2 (C2): a retracted request prefilled again (rebootstrap) is charged
        its prompt plus output at its prefill. Decode bound a grant of the prompt alone,
        which its prefill could never spend."""
        peers = ["p0", "p1", "p2"]
        queue, stages = self._split_rig(peers)
        self._split_req(queue, stages["p0"], "p0", "re", 100_000, output=50)
        self.assertEqual(self._split_pass(queue, stages, 10_000_000), ["re"])
        # Where the even share (150,000 // 3) cannot admit it, its grant covers both.
        queue, stages = self._split_rig(peers)
        re = self._split_req(queue, stages["p0"], "p0", "re", 100_000, output=50)
        self.assertEqual(self._split_pass(queue, stages, 150_000), ["re"])
        grants = stages["p0"]._decode_credits["d"][2:]
        self.assertEqual(grants, (re.bootstrap_room, 100_050))

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_decode_room"),
        "this tree has no per-DP decode credit (P overlay)",
    )
    def test_decode_headroom_charges_what_decode_allocates_by(self):
        """Review F4 (C6): decode allocates a request at its page-rounded length plus
        its reserve or, with nothing running, plus min(max_new_tokens, 4096). A
        700,000-token request on an idle DP with 703,000 free needs 704,096: admitted at
        its prefill on its length, refused at decode, and no shortfall asked anyone for
        room. Its grant now falls short by what decode lacks, the shortfall asks for
        it, and the request is admitted once decode has it."""
        queue, stages = self._split_rig(["p0"], page=64, reserve=512)
        big = self._split_req(
            queue, stages["p0"], "p0", "big", 700_000, max_new_tokens=100_000
        )
        self.assertEqual(self._split_pass(queue, stages, 703_000), [])
        self.assertEqual(queue.headroom_shortfall, 704_096 - 703_000)
        self.assertEqual(
            stages["p0"]._decode_credits["d"],
            (0, 63, big.bootstrap_room, 700_000 - 1_096),
        )
        self.assertEqual(self._split_pass(queue, stages, 704_096), ["big"])
        self.assertEqual(queue.headroom_shortfall, 0)
        # With requests running, it needs its pages (700,032) plus the reserve only.
        queue, stages = self._split_rig(["p0"], page=64, reserve=512)
        self._split_req(
            queue, stages["p0"], "p0", "big", 700_000, max_new_tokens=100_000
        )
        self.assertEqual(self._split_pass(queue, stages, 700_543, 10**6), [])
        self.assertEqual(queue.headroom_shortfall, 1)
        self.assertEqual(self._split_pass(queue, stages, 700_544, 10**6), ["big"])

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
            mgr.decode_headroom, mgr.decode_headroom_at = {}, {}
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
        mgr.decode_headroom_stamps, mgr.decode_headroom_at = {}, {}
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
        scheduler.disagg_prefill_early_send_stats = {"early": 0, "waited": 0}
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


    def _last_launch_stage(self):
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler.chunked_req = None
        scheduler._pp_early_send_hold_loaded = False
        scheduler._pp_early_send_when_ready = True
        scheduler._pp_ready_at_last_launch = True
        scheduler.pp_group = SimpleNamespace(is_last_rank=False)
        scheduler.disagg_prefill_early_send_pending = deque()
        scheduler.disagg_prefill_early_sent_rids = set()
        scheduler.disagg_prefill_early_send_stats = {"early": 0, "deferred": 0}
        scheduler._send_kv_chunk = Mock()
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(just_bound=[])
        return scheduler

    def _last_launch_req(self, rid, **fields):
        base = dict(
            extend_end=4,
            origin_input_ids=[0] * 4,
            metadata_buffer_index=0,
            discard_output_reason=None,
            return_logprob=False,
            return_sampling_mask=False,
            grammar=None,
            bootstrap_host="decode",
            disagg_admit_noted=True,
            disagg_kv_sender=Mock(supports_host_tensor_indices=True),
        )
        base.update(fields)
        return self._admit_req(rid, **base)

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_ready_at_last_launch"),
        "this tree has no ready-at-last-launch (P overlay)",
    )
    def test_ready_at_last_launch_parks_kv_until_decode_binds_in_its_order(self):
        scheduler = self._last_launch_stage()
        queue = scheduler.disagg_prefill_bootstrap_queue
        a, b = self._last_launch_req("a"), self._last_launch_req("b")
        mid = self._last_launch_req("mid", extend_end=2)
        event = Mock()
        event.query.return_value = True
        batch = SimpleNamespace(reqs=[a, b, mid], forward_iter=5)
        scheduler._pp_pd_early_send_last_chunks(batch, None, event)
        # Readiness at the last chunk's launch (the sender sends it from the last stage).
        a.disagg_kv_sender.mark_prefill_complete.assert_called_once_with()
        b.disagg_kv_sender.mark_prefill_complete.assert_called_once_with()
        mid.disagg_kv_sender.mark_prefill_complete.assert_not_called()
        # Nothing leaves before decode binds: the KV stays in this stage's pages.
        self.assertEqual(list(scheduler.disagg_prefill_early_send_pending), [])
        self.assertEqual(a.disagg_admit_stash, (5, event, None, 0))
        self.assertEqual(b.disagg_admit_stash, (5, event, None, 1))
        # Decode full at readiness: its relayed poll binds nothing, nothing moves.
        scheduler._pp_pd_send_bound()
        scheduler._pp_pd_flush_early_sends(5)
        scheduler._send_kv_chunk.assert_not_called()
        # Decode frees room and allocates b first (its queue order): only b sends.
        b.pending_bootstrap = False
        queue.just_bound = [b]
        scheduler._pp_pd_send_bound()
        scheduler._pp_pd_flush_early_sends(5)
        self.assertEqual(scheduler.disagg_prefill_early_sent_rids, {"b"})
        self.assertEqual(scheduler._send_kv_chunk.call_count, 1)
        self.assertIsNotNone(a.disagg_admit_stash)
        a.pending_bootstrap = False
        queue.just_bound = [a]
        scheduler._pp_pd_send_bound()
        scheduler._pp_pd_flush_early_sends(5)
        self.assertEqual(scheduler.disagg_prefill_early_sent_rids, {"a", "b"})
        self.assertEqual(scheduler._send_kv_chunk.call_count, 2)

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_ready_at_last_launch"),
        "this tree has no ready-at-last-launch (P overlay)",
    )
    def test_ready_at_last_launch_last_stage_tells_decode_and_stashes_its_token(self):
        scheduler = self._last_launch_stage()
        ready = Mock()
        scheduler.pp_group = SimpleNamespace(is_last_rank=True)
        scheduler.forward_stream_ctx = nullcontext()
        scheduler.device_module = SimpleNamespace(
            Event=lambda: ready, current_stream=lambda: None
        )
        req = self._last_launch_req("r")
        batch = SimpleNamespace(reqs=[req], forward_iter=7)
        result = SimpleNamespace(next_token_ids="tok")
        with patch("sglang.srt.disaggregation.prefill.async_d2h", lambda t: t):
            scheduler._pp_pd_early_send_last_chunks(batch, result, Mock())
        req.disagg_kv_sender.mark_prefill_complete.assert_called_once_with()
        # Its slice sends after its forward and the token's D2H, once decode binds.
        self.assertEqual(req.disagg_admit_stash, (7, ready, "tok", 0))
        self.assertEqual(list(scheduler.disagg_prefill_early_send_pending), [])

    def _on_arrival_stage(self, on=True):
        """A stage of SGLANG_PP_PD_SEND_LAUNCHED_ON_ARRIVAL: ready at the last launch, send
        on arrival, with the PP consensus store (the switch's preconditions)."""
        scheduler = self._last_launch_stage()
        scheduler._pp_pd_launched_on_arrival = on
        scheduler._pp_pd_send_on_arrival = True
        scheduler._wd_on = False
        scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = None
        scheduler.disagg_prefill_inflight_queue = []
        scheduler.send_kv_chunk = Mock()
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            just_bound=[], admit_unbound=[], bind_destinations=Mock(return_value=True)
        )
        return scheduler

    def _launch(self, scheduler, reqs, event, forward_iter=5):
        scheduler._pp_pd_early_send_last_chunks(
            SimpleNamespace(reqs=reqs, forward_iter=forward_iter), None, event
        )
        scheduler.disagg_prefill_bootstrap_queue.admit_unbound.extend(reqs)

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_launched_on_arrival"),
        "this tree has no SGLANG_PP_PD_SEND_LAUNCHED_ON_ARRIVAL (P overlay)",
    )
    def test_launched_on_arrival_sends_on_its_own_destinations_before_the_relay(self):
        scheduler = self._on_arrival_stage()
        queue = scheduler.disagg_prefill_bootstrap_queue
        a, b = self._last_launch_req("a"), self._last_launch_req("b")
        event = Mock()
        event.query.return_value = True
        self._launch(scheduler, [a, b], event)
        # a's destinations reached this stage; b's did not. PP0's relayed poll has bound
        # neither (it reaches this stage passes later).
        with patch(
            "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
            return_value=[KVPoll.WaitingForInput, KVPoll.Bootstrapping],
        ) as poll:
            scheduler.send_parked_on_arrival()
        # One poll, as without the switch, now also over the launched last chunks.
        poll.assert_called_once()
        self.assertEqual(
            poll.call_args.args[0], [a.disagg_kv_sender, b.disagg_kv_sender]
        )
        # a's slice leaves at once (its forward ended): decode's pages wait for no relay.
        scheduler._send_kv_chunk.assert_called_once()
        self.assertIs(scheduler._send_kv_chunk.call_args.args[0], a)
        queue.bind_destinations.assert_called_once_with(a)
        self.assertTrue(a.disagg_sent_on_arrival)
        self.assertIsNone(a.disagg_admit_stash)
        self.assertEqual(b.disagg_admit_stash, (5, event, None, 1))
        # Transport only: the binding and the early-sent set wait for the relay.
        self.assertTrue(a.pending_bootstrap)
        self.assertEqual(scheduler.disagg_prefill_early_sent_rids, set())
        # The relay binds a (alike on every stage): a joins the set, nothing is sent twice.
        a.pending_bootstrap = False
        queue.just_bound = [a]
        scheduler._pp_pd_send_bound()
        scheduler._pp_pd_flush_early_sends(5)
        self.assertEqual(scheduler.disagg_prefill_early_sent_rids, {"a"})
        self.assertEqual(scheduler._send_kv_chunk.call_count, 1)
        # b, bound by the relay first, sends as without the switch.
        b.pending_bootstrap = False
        queue.just_bound = [b]
        scheduler._pp_pd_send_bound()
        scheduler._pp_pd_flush_early_sends(5)
        self.assertEqual(scheduler.disagg_prefill_early_sent_rids, {"a", "b"})
        self.assertEqual(scheduler._send_kv_chunk.call_count, 2)

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_launched_on_arrival"),
        "this tree has no SGLANG_PP_PD_SEND_LAUNCHED_ON_ARRIVAL (P overlay)",
    )
    def test_launched_on_arrival_off_waits_for_the_relay(self):
        scheduler = self._on_arrival_stage(on=False)
        a = self._last_launch_req("a")
        event = Mock()
        event.query.return_value = True
        self._launch(scheduler, [a], event)
        with patch(
            "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
            return_value=[],
        ) as poll:
            scheduler.send_parked_on_arrival()
        self.assertEqual(poll.call_args.args[0], [])
        scheduler._send_kv_chunk.assert_not_called()
        self.assertEqual(a.disagg_admit_stash, (5, event, None, 0))

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_launched_on_arrival"),
        "this tree has no SGLANG_PP_PD_SEND_LAUNCHED_ON_ARRIVAL (P overlay)",
    )
    def test_launched_on_arrival_last_stage_sends_its_token_once_the_forward_ends(self):
        scheduler = self._on_arrival_stage()
        ready = Mock()
        ready.query.return_value = False
        scheduler.pp_group = SimpleNamespace(is_last_rank=True)
        scheduler.forward_stream_ctx = nullcontext()
        scheduler.device_module = SimpleNamespace(
            Event=lambda: ready, current_stream=lambda: None
        )
        req = self._last_launch_req("r")
        with patch("sglang.srt.disaggregation.prefill.async_d2h", lambda t: t):
            scheduler._pp_pd_early_send_last_chunks(
                SimpleNamespace(reqs=[req], forward_iter=7),
                SimpleNamespace(next_token_ids=[11]),
                Mock(),
            )
        scheduler.disagg_prefill_bootstrap_queue.admit_unbound.append(req)
        # Destinations arrive while the forward runs: queued, nothing waits on it.
        with patch(
            "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
            return_value=[KVPoll.WaitingForInput],
        ):
            scheduler.send_parked_on_arrival()
        ready.synchronize.assert_not_called()
        scheduler._send_kv_chunk.assert_not_called()
        self.assertEqual(len(scheduler.disagg_prefill_early_send_pending), 1)
        # The forward and the token's D2H end: the next flush sends it with the token.
        ready.query.return_value = True
        scheduler._pp_pd_flush_early_sends()
        scheduler._send_kv_chunk.assert_called_once()
        self.assertEqual(scheduler._send_kv_chunk.call_args.kwargs["first_output_id"], 11)
        self.assertTrue(scheduler._send_kv_chunk.call_args.kwargs["send_aux"])

    @unittest.skipUnless(
        hasattr(SchedulerDisaggregationPrefillMixin, "_pp_pd_launched_on_arrival")
        and hasattr(SchedulerDisaggregationPrefillMixin, "_abort_at_result"),
        "this tree has no SGLANG_PP_PD_SEND_LAUNCHED_ON_ARRIVAL (P overlay)",
    )
    def test_launched_on_arrival_abort_at_result_waits_for_the_naming(self):
        # A stage may have posted an admitted request before the binding, so an abort
        # at its result frees nothing until PP0 names it, alike on every stage.
        for on, named in ((True, True), (False, False)):
            with self.subTest(on=on):
                scheduler = self._on_arrival_stage(on=on)
                scheduler._pp_se_store = object()
                scheduler._forget_early_sent = Mock(return_value=False)
                scheduler._pp_pd_abort_after_send = Mock()
                scheduler._retire_aborted_prefill_result = Mock(return_value=False)
                req = self._last_launch_req("x", disagg_round=0)
                scheduler._abort_at_result(req, [])
                self.assertEqual(scheduler._pp_pd_abort_after_send.called, named)
                self.assertEqual(
                    scheduler._retire_aborted_prefill_result.called, not named
                )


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
            disagg_local_release_age=1,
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
        scheduler._wait_local_send_ended = Mock()
        scheduler._apply_deferred_frees = Mock()
        scheduler._count_local_release = Mock()

        def release(r, cache, checkpoint):
            HybridReqToTokenPool.free_mamba_cache(pool, r)

        with patch(
            "sglang.srt.disaggregation.prefill.release_kv_cache", side_effect=release
        ):
            scheduler._pp_pd_local_release_due()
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
        scheduler._wait_local_send_ended = Mock()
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


class _FakeEvent:
    """CUDA event stand-in: query() is False for the first `pending` calls; records its constructor flags."""

    made = []

    def __init__(self, pending=0, blocking=False):
        self.pending, self.blocking, self.queries, self.syncs, self.recorded = pending, blocking, 0, 0, []
        _FakeEvent.made.append(self)

    def query(self):
        self.queries += 1
        self.pending -= 1
        return self.pending < 0

    def record(self, stream):
        self.recorded.append(stream)

    def synchronize(self):
        self.syncs += 1


class _FakeStream:
    def __init__(self):
        self.waited = []

    def wait_event(self, ev):
        self.waited.append(ev)

    def wait_stream(self, st):
        self.waited.append(st)


class TestTransferBlockingWait(CustomTestCase):
    """SGLANG_DISAGG_TRANSFER_BLOCKING_WAIT (pp0offcpu-1224): transfer workers wait for a pending CUDA event parked in
    the driver (GIL released) instead of query + sleep(1e-4); 0 keeps the poll, ab alternates per diag interval."""

    def setUp(self):
        _FakeEvent.made = []
        self.kv_mgr = SimpleNamespace(
            transfer_timeout=300.0, request_status={}, check_status=Mock(), fail_room_on_timeout=Mock()
        )

    def wait(self, tw, work):
        from sglang.srt.disaggregation.mooncake import conn as mc

        with patch.object(mc, "TRANSFER_BLOCKING_WAIT", tw), patch.object(
            mc.time, "sleep"
        ) as sleep, patch("torch.cuda.Stream", _FakeStream), patch(
            "torch.cuda.Event", lambda blocking=False: _FakeEvent(blocking=blocking)
        ):
            mc._wait_cuda_bounded(self.kv_mgr, work, 7, "wait_event")
        return sleep

    def test_default_polls_as_before(self):
        from sglang.srt.disaggregation.common.utils import TransferBlockingWait

        tw, work = TransferBlockingWait("0"), _FakeEvent(pending=3)
        sleep = self.wait(tw, work)
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual(work.queries, 4)
        self.assertEqual((tw.ready, tw.parks, tw.polled, tw.polls), (0, 0, 0, 0))
        self.assertEqual(len(_FakeEvent.made), 1)

    def test_on_parks_once_on_a_blocking_event_behind_the_work(self):
        from sglang.srt.disaggregation.common.utils import TransferBlockingWait

        tw, work = TransferBlockingWait("1"), _FakeEvent(pending=5)
        sleep = self.wait(tw, work)
        sleep.assert_not_called()
        self.assertEqual(work.queries, 1)
        park = _FakeEvent.made[-1]
        self.assertTrue(park.blocking)
        self.assertEqual(park.syncs, 1)
        self.assertEqual(park.recorded[0].waited, [work])
        self.assertEqual((tw.ready, tw.parks), (0, 1))
        self.kv_mgr.fail_room_on_timeout.assert_not_called()
        # A ready event returns at once; the thread's stream and event are reused.
        self.wait(tw, _FakeEvent(pending=0))
        self.assertEqual((tw.ready, tw.parks, len(_FakeEvent.made)), (1, 1, 3))

    def test_ab_alternates_per_take_and_counts_both_modes(self):
        from sglang.srt.disaggregation.common.utils import TransferBlockingWait

        tw = TransferBlockingWait("ab")
        self.assertFalse(tw.on)
        self.assertEqual(self.wait(tw, _FakeEvent(pending=2)).call_count, 2)
        got = tw.take()
        self.assertEqual((got["mode"], got["polled"], got["polls"], got["parks"]), ("poll", 1, 2, 0))
        self.assertTrue(tw.on)
        self.wait(tw, _FakeEvent(pending=2))
        got = tw.take()
        self.assertEqual((got["mode"], got["polled"], got["parks"]), ("park", 0, 1))
        self.assertFalse(tw.on)
        with self.assertRaises(AssertionError):
            TransferBlockingWait("2")

    def test_diag_books_switches_per_phase_and_carries_evwait(self):
        from sglang.srt.disaggregation.common import utils as du
        from sglang.srt.managers import pp_bubble_diag as pbd

        tw = du.TransferBlockingWait("ab")
        with patch.object(pbd, "_THREAD_CPU", True), patch.object(pbd, "_OFFCPU", True), patch.object(
            du, "TRANSFER_BLOCKING_WAIT", tw
        ), patch.dict("os.environ", {"SGLANG_DISAGG_TRANSFER_BLOCKING_WAIT": "ab"}):
            d = pbd.PPBubbleDiag(0)
            d.phase("admit")
            time.sleep(0.002)
            d.phase("launch")
            stats = d.snapshot(1.0)
        why = stats["host_offcpu_why"]
        self.assertGreaterEqual(why["admit"][0], 1)
        self.assertEqual(len(why["admit"]), 4)
        self.assertEqual(stats["evwait"]["mode"], "poll")
        self.assertTrue(tw.on)
        with patch.object(pbd, "_THREAD_CPU", True), patch.object(pbd, "_OFFCPU", False), patch.dict(
            "os.environ", {"SGLANG_DISAGG_TRANSFER_BLOCKING_WAIT": "0"}
        ):
            stats = pbd.PPBubbleDiag(0).snapshot(1.0)
        self.assertNotIn("host_offcpu_why", stats)
        self.assertNotIn("evwait", stats)


if __name__ == "__main__":
    unittest.main()
