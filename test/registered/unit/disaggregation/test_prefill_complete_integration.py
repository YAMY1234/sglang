"""Exercise the allocation policy through production transport and queue methods."""

import threading
import time
import unittest
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
import zmq

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.srt.disaggregation.common.conn import (
    CommonKVReceiver,
    KVTransferError,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.disaggregation.fake import conn as fake_conn
from sglang.srt.disaggregation.fake.conn import FakeKVReceiver, FakeKVSender
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
    MooncakeKVReceiver,
    MooncakeKVSender,
)
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import (
    TransferBackend,
    poll_and_all_reduce_prefill_pp_sections,
)
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.managers.data_parallel_controller import DataParallelController
from sglang.srt.managers.dp_decode_placement import (
    DecodeLanding,
    DecodeRebind,
    LandingBinder,
)
from sglang.srt.managers.io_struct import DecodeBootstrapEndpointsReq
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    publish,
    reset_context,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    FakeReq,
    decode_queue,
    leaving_retirer,
    release_only_retirer,
)
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

# The decode manager's control endpoint in TestAllocationIntegration.
DECODE = ("decode", 2)
# Decode's complete transfer info for room 1, as the prefill bootstrap thread
# receives it (no destination indices: nothing here runs the transfer worker).
TRANSFER_INFO = [b"1", b"decode", b"2", b"decode:5", b"", b"", b"", b"1"]


class _ChunkedSlot(SimpleNamespace):
    """A partial scheduler whose chunked slot is its CHUNKED list."""

    chunked_req = Scheduler.chunked_req


class _BroadcastGroup:
    """Stands in for the PP group's object broadcast in one process."""

    def __init__(self):
        self.obj = None

    def broadcast_object(self, obj, src=0):
        if obj is not None:
            self.obj = obj
        return self.obj


class TestAllocationIntegration(CustomTestCase):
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
        self.delivered = []
        self.prefill = self.manager("prefill", 1)
        self.decode = self.manager("decode", 2)
        self.endpoints = {("prefill", 1): self.prefill, ("decode", 2): self.decode}

    def manager(self, ip, port):
        mgr = MooncakeKVManager.__new__(MooncakeKVManager)
        mgr.customized_info_enabled = False
        mgr.exchange_aux_item_lens = False
        mgr.local_ip, mgr.rank_port = ip, port
        mgr.kv_args = SimpleNamespace(aux_data_ptrs=[], aux_item_lens=[])
        mgr.request_status = {}
        mgr._node_failure_count = 0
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
        mgr.enable_trace = False
        mgr.enable_staging = False
        mgr.is_dummy_cp_rank = False
        mgr._staging_outstanding = {}
        mgr._staging_lock = threading.Lock()
        mgr._prefill_unique_rank = Mock(return_value=0)
        mgr.get_session_id = Mock(return_value="decode-session")
        mgr._send_multipart_locked = lambda endpoint, msg, **kw: self.wire.append(
            (endpoint, msg)
        )
        return mgr

    def flush(self):
        while self.wire:
            endpoint, msg = self.wire.popleft()
            self.delivered.append((endpoint, msg))
            ip, port = endpoint.removeprefix("tcp://").split(":")
            mgr = self.endpoints[(ip, int(port))]
            if isinstance(mgr, zmq.Socket):
                # A DP controller's prefill input (bind at landing).
                mgr.send_multipart(msg)
                continue
            if mgr.deferred_bootstrap is not None:
                mgr._handle_bootstrap_message(msg)
                continue
            if mgr.handle_abort_ack_message(msg):
                continue
            if msg[0] in (b"CHUNK_READY", MooncakeKVManager.AUX_DATA_HEADER):
                continue  # order markers only (test_void_*)
            room, status, rank, reason = mgr.parse_kv_status_message(msg)
            mgr.apply_prefill_status(
                bootstrap_room=room,
                status=status,
                prefill_rank=rank,
                failure_reason=reason,
            )

    def pp_stages(self, pp_size):
        """Prefill managers of one PP server; stage statuses replicate to stage 0."""
        group = _BroadcastGroup()
        stages = [self.prefill]
        for pp_rank in range(1, pp_size):
            stages.append(self.manager("prefill", 1 + 2 * pp_rank))
        for pp_rank, mgr in enumerate(stages):
            mgr.request_status = PPConsensusStore(pp_size, pp_rank, group)
            self.addCleanup(mgr.request_status.close)
            mgr._prefill_unique_rank = Mock(return_value=pp_rank)
            self.endpoints[(mgr.local_ip, mgr.rank_port)] = mgr
        return stages

    def wait_until(self, condition):
        deadline = time.monotonic() + 5
        while not condition():
            self.assertLess(time.monotonic(), deadline, "condition not met")
            time.sleep(0.01)

    def sender(self, room=1):
        return MooncakeKVSender(self.prefill, "prefill:8998", room)

    def receiver(
        self,
        room=1,
        policy="prefill_complete",
        stages=None,
        decode=None,
        fan_in=1,
        landed=False,
        bootstrapped_by=None,
    ):
        stages = stages or [self.prefill]
        decode = decode or self.decode
        receiver = MooncakeKVReceiver(decode, "prefill:8998", room)
        receiver.landed = landed
        receiver.bootstrapped_by = bootstrapped_by
        receiver.bootstrap_infos = [
            {"rank_ip": mgr.local_ip, "rank_port": mgr.rank_port} for mgr in stages
        ]
        decode.prefill_info_table = {
            receiver.bootstrap_addr: PrefillServerInfo(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=len(stages),
                page_size=1,
                kv_cache_dtype=None,
                follow_bootstrap_room=True,
                decode_allocation_policy=policy,
                target_tp_rank=0,
                target_tp_ranks=[0],
                target_cp_ranks=[0],
                target_pp_ranks=list(range(len(stages))),
                required_dst_info_num=fan_in,
                required_prefill_response_num=len(stages),
            )
        }

        def connect(info):
            endpoint = f"tcp://{info['rank_ip']}:{info['rank_port']}"
            sock = SimpleNamespace(
                send_multipart=lambda msg: self.wire.append((endpoint, msg))
            )
            return sock, threading.Lock()

        receiver._connect_to_bootstrap_server = Mock(side_effect=connect)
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

    def test_decode_ranks_pulling_one_prefill_rank_all_admit(self):
        """Decode DCP ranks sharing a prefill rank all hear the room's readiness."""
        second = self.manager("decode", 3)
        self.endpoints[("decode", 3)] = second
        sender = self.sender()
        receivers = [
            self.receiver(decode=mgr, fan_in=2) for mgr in (self.decode, second)
        ]
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        for receiver in receivers:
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
                    bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
                )
                self.flush()
                # The transfer worker's Success reaches decode before release.
                self.assertEqual(receiver.poll(), KVPoll.Success)
                self.assertEqual(sender.poll(), KVPoll.Success)
                sender.clear()
                receiver.clear()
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

    def test_peer_with_dummy_prefill_ranks_fails_request(self):
        """An MLA prefill wider than decode has dummy ranks that never report Success."""
        receiver = self.receiver()
        info = self.decode.prefill_info_table[receiver.bootstrap_addr]
        info.attn_tp_size, info.target_tp_ranks = 2, [0, 1]
        with patch.object(receiver, "_setup_bootstrap_infos") as setup:
            CommonKVReceiver.init(receiver, 0)
        self.assertEqual(receiver.conclude_state, KVPoll.Failed)
        self.assertIn(
            "at least the prefill attention TP", self.decode.failure_records[1]
        )
        setup.assert_not_called()

    def test_scheduler_does_not_reserve_request_rows_for_unready_prefill(self):
        sender, receiver = self.sender(), self.receiver()
        req = FakeReq(
            rid="req",
            bootstrap_room=1,
            finished_reason=None,
            return_logprob=False,
            time_stats=MagicMock(),
        )
        entry = DecodeRequest(req=req, kv_receiver=receiver)
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.queue = decode_queue(ListKind.PD_PREALLOC, [entry])
        queue.transfer_queue = SimpleNamespace(
            queue=decode_queue(ListKind.PD_RECEIVING)
        )
        queue._num_published_destinations = 0
        queue.pp_size, queue.tp_rank = 1, 0
        queue.gloo_group = object()
        queue._resolve_pending_reqs = Mock()
        queue._uses_swa_tail_prealloc = Mock(return_value=False)
        queue.token_to_kv_pool_allocator = SimpleNamespace(
            pools_share_memory=False, window_pool_names=lambda: ()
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
            self.assertEqual(
                queue.move_preallocated(queue.transfer_queue.queue), ([], [])
            )
            self.flush()
            self.assertFalse(entry.waiting_for_input)
            queue.req_to_metadata_buffer_idx_allocator.available_size.assert_not_called()
            queue.req_to_token_pool.available_size.assert_not_called()
            sender.mark_prefill_complete()
            self.flush()
            self.assertEqual(
                queue.move_preallocated(queue.transfer_queue.queue), ([], [])
            )
        self.assertTrue(entry.waiting_for_input)
        queue.req_to_metadata_buffer_idx_allocator.available_size.assert_called_once()
        queue.req_to_token_pool.available_size.assert_called_once()
        self.assertEqual(list(queue.queue.items()), [entry])

    def test_landed_request_rebinds_to_a_lighter_rank_without_abort(self):
        sender, receiver = self.sender(), self.receiver()
        recv_req = MagicMock()
        req = FakeReq(
            rid="req",
            bootstrap_room=1,
            finished_reason=None,
            return_logprob=False,
            time_stats=MagicMock(),
            origin_input_ids=[0] * 100,
            disagg_rebound_from=None,
            disagg_prefill_dp_rank=0,
            rebind_source=recv_req,
        )
        entry = DecodeRequest(req=req, kv_receiver=receiver)
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.queue = decode_queue(ListKind.PD_PREALLOC, [entry])
        queue.transfer_queue = SimpleNamespace(
            queue=decode_queue(ListKind.PD_RECEIVING)
        )
        queue._num_published_destinations = 0
        queue.pp_size, queue.tp_rank = 1, 0
        queue.gloo_group = object()
        queue._resolve_pending_reqs = Mock()
        queue._uses_swa_tail_prealloc = Mock(return_value=False)
        queue.token_to_kv_pool_allocator = SimpleNamespace(
            pools_share_memory=False, window_pool_names=lambda: ()
        )
        queue._allocatable_token_budgets = Mock(return_value=100000)
        queue._hicache_pending_restore_tokens = Mock(return_value=0)
        rows = SimpleNamespace(num_reqs=[2, 3], context_tokens=[200, 300])
        sent = []
        queue.rebind = DecodeRebind(dp_rank=0, req_cost_tokens=100, send=sent.append)
        queue.kv_manager = self.decode
        queue.scheduler = SimpleNamespace(
            running_batch=SimpleNamespace(reqs=[]),
            enable_priority_scheduling=False,
            enable_hisparse=False,
            enable_lora=False,
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            dp_attn_adapter=SimpleNamespace(load_rows=rows),
            request_retirer=leaving_retirer(),
        )
        queue.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=Mock(return_value=1)
        )
        queue.req_to_token_pool = SimpleNamespace(available_size=Mock(return_value=0))
        sender.mark_prefill_complete()
        self.flush()
        with patch(
            "sglang.srt.disaggregation.decode.poll_and_all_reduce",
            side_effect=lambda receivers, group: [r.poll() for r in receivers],
        ):
            # This rank is the lighter one: the request lands here.
            queue.move_preallocated(queue.transfer_queue.queue)
            self.assertEqual(sent, [])
            self.assertEqual(list(queue.queue.items()), [entry])
            # Another rank now carries less even with the request: hand it over.
            rows.num_reqs = [5, 1]
            queue.move_preallocated(queue.transfer_queue.queue)
        self.assertEqual(sent, [recv_req])
        self.assertEqual(recv_req.disagg_rebound_from, 0)
        self.assertEqual(recv_req.disagg_rebound_loads, [700, 400])
        # The next rank's REBIND names this rank's registration.
        self.assertEqual(recv_req.disagg_bootstrap_by, "decode:2")
        self.assertIsNone(req.rebind_source)
        self.assertIsNone(entry.kv_receiver)
        queue.scheduler.request_retirer.release.assert_called_once_with(
            req, checkpoint=False
        )
        self.assertEqual(list(queue.queue.items()), [])
        # Dropped without an ABORT, so the prefill keeps the room.
        self.assertEqual(list(self.wire), [])
        self.assertNotIn(1, self.decode.request_status)
        self.assertEqual(queue.req_to_token_pool.available_size.call_count, 1)

    def test_rebound_rank_receives_the_landed_kv_without_bootstrap(self):
        second = self.manager("decode", 3)
        self.endpoints[("decode", 3)] = second
        sender, first = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(first.poll(), KVPoll.WaitingForInput)
        first.abort_notified = True
        first.clear()

        rebound = self.receiver(
            decode=second, landed=True, bootstrapped_by=("decode:2", 0.0)
        )
        # No BOOTSTRAP: a REBIND takes the room over from the first rank, and
        # the prefill answers nothing (the rank already holds the readiness).
        [(at, rebind)] = self.wire
        self.assertEqual((at, rebind[0]), ("tcp://prefill:1", b"REBIND"))
        self.flush()
        self.assertEqual(list(self.wire), [])
        self.assertEqual(self.prefill.deferred_bootstrap.rooms[1].endpoints, [("decode", 3)])
        self.assertEqual(rebound.poll(), KVPoll.WaitingForInput)
        self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[("decode", 3)]
        )
        self.flush()
        self.assertEqual(rebound.poll(), KVPoll.Success)
        self.assertNotIn(1, self.decode.request_status)

    def test_void_after_a_rebind_stays_behind_the_new_ranks_kv(self):
        """Eager recompute after a re-bind A -> B: REQUEST and DRAINED reach B
        behind the room's CHUNK_READY/AUX; A hears nothing after the hand-off."""
        second = self.manager("decode", 3)
        self.endpoints[("decode", 3)] = second
        self.enable_eager(self.prefill, self.decode, second)
        sender, first = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        first.abort_notified = True
        first.clear()
        handed_off = len(self.delivered)

        rebound = self.receiver(
            decode=second, landed=True, bootstrapped_by=("decode:2", 0.0)
        )
        self.assertEqual(
            self.landed_kv_then_void(second, rebound),
            ["CHUNK_READY", "AUX", "REQUEST", "DRAINED"],
        )
        self.assertEqual(
            [at for at, _ in self.delivered[handed_off:] if at == "tcp://decode:2"], []
        )

    def controller(self, stages=None):
        """The DP controller under bind at landing: its prefill input is a real
        ZMQ PULL socket, and its binder knows the prefill's endpoints from a
        rank that bootstrapped a request (room 2) itself."""
        ctx = zmq.Context()
        self.addCleanup(ctx.destroy, linger=0)
        pull = ctx.socket(zmq.PULL)
        port = pull.bind_to_random_port("tcp://127.0.0.1")
        push = ctx.socket(zmq.PUSH)
        push.connect(f"tcp://127.0.0.1:{port}")
        self.endpoints[("127.0.0.1", port)] = push
        published = []
        DecodeLanding(send=published.append).publish(
            self.receiver(room=2, stages=stages), 0
        )
        self.flush()
        binder = LandingBinder(("127.0.0.1", port), waiting_timeout_s=5)
        binder.learn(*published)
        return pull, binder

    def bootstrap_at_controller(self, binder, stages=None):
        """The controller holds room 1's request and sends its BOOTSTRAP to
        every prefill stage."""
        stages = stages or [self.prefill]
        req = FakeReq(
            rid="req",
            bootstrap_room=1,
            bootstrap_host="prefill",
            bootstrap_port=8998,
            disagg_prefill_dp_rank=None,
        )
        dpc = DataParallelController.__new__(DataParallelController)
        dpc.landing = binder
        dpc._prefill_sockets = {
            endpoint: SimpleNamespace(
                send_multipart=lambda msg, at=endpoint: self.wire.append((at, msg))
            )
            for endpoint in (f"tcp://{m.local_ip}:{m.rank_port}" for m in stages)
        }
        self.assertTrue(dpc._bootstrap_at_controller(req))
        self.flush()
        for mgr in stages:
            self.assertEqual(
                mgr.deferred_bootstrap.rooms[1].endpoints, [binder.endpoint]
            )
        return req

    def recv(self, sock):
        self.assertTrue(sock.poll(5000), "nothing reached the controller")
        return sock.recv_multipart()

    def test_controller_bootstrapped_request_lands_on_a_rank_without_bootstrap(self):
        ctrl, binder = self.controller()
        sender = self.sender()
        req = self.bootstrap_at_controller(binder)
        sender.mark_prefill_complete()
        self.flush()
        ready = self.recv(ctrl)
        self.assertEqual(ready, [b"1", str(KVPoll.WaitingForInput).encode(), b"0"])
        self.assertIs(binder.on_message(ready), req)
        self.assertEqual(req.disagg_bootstrap_by, "127.0.0.1:%d" % binder.endpoint[1])
        self.assertTrue(req.disagg_landed)

        rank = self.manager("decode", 3)
        self.endpoints[("decode", 3)] = rank
        landed = self.receiver(
            decode=rank,
            landed=True,
            bootstrapped_by=(req.disagg_bootstrap_by, req.disagg_bootstrap_age_s),
        )
        # Admitted at once: nothing waits for the prefill.
        self.assertEqual(landed.poll(), KVPoll.WaitingForInput)
        # _setup_bootstrap_infos, patched here, marks the real prefill ranks.
        landed.bootstrap_infos[0]["is_dummy"] = False
        landed.send_metadata(np.array([0], dtype=np.int32), aux_index=0)
        [(at_rebind, rebind), (at_info, transfer_info)] = self.wire
        self.wire.clear()
        # REBIND rides the TransferInfo's socket, right ahead of it.
        self.assertEqual((at_rebind, at_info), ("tcp://prefill:1",) * 2)
        self.assertEqual(
            rebind,
            [b"REBIND", b"1", b"decode", b"3", b"127.0.0.1",
             str(binder.endpoint[1]).encode(), b"1", b"1"],
        )
        # One receive pass takes both; the prefill answers neither.
        self.receive_on_bootstrap_thread(self.prefill, rebind, transfer_info)
        self.assertEqual(self.prefill.deferred_bootstrap.rooms[1].endpoints, [("decode", 3)])
        self.assertEqual(list(self.wire), [])
        self.prefill.conclude_transfer(bootstrap_room=1, status=KVPoll.Success)
        self.flush()
        self.assertEqual(landed.poll(), KVPoll.Success)
        self.assertEqual(ctrl.poll(100), 0)

    def test_controller_lands_a_pp_request_once_every_stage_reported(self):
        """SGLANG_DP_DECODE_LAND_AFTER_ALL_STAGES: each PP stage reports the
        room once; the last one places it, and at the landed rank's REBIND no
        stage has readiness left to send."""
        stages = self.pp_stages(4)
        with patch.dict("os.environ", {"SGLANG_DP_DECODE_LAND_AFTER_ALL_STAGES": "1"}):
            ctrl, binder = self.controller(stages)
        senders = [MooncakeKVSender(mgr, "prefill:8998", 1) for mgr in stages]
        req = self.bootstrap_at_controller(binder, stages)
        for pp_rank in (0, 1, 2):
            senders[pp_rank].mark_prefill_complete()
            self.flush()
            ready = self.recv(ctrl)
            self.assertEqual(ready, [b"1", str(KVPoll.WaitingForInput).encode(), str(pp_rank).encode()])
            self.assertIsNone(binder.on_message(ready))
        senders[1].mark_prefill_complete()
        self.flush()
        self.assertEqual(ctrl.poll(100), 0)
        senders[3].mark_prefill_complete()
        self.flush()
        self.assertIs(binder.on_message(self.recv(ctrl)), req)
        self.assertTrue(req.disagg_landed)
        self.assertEqual((binder.held, binder.reported), ({}, {}))

        rank = self.manager("decode", 3)
        self.endpoints[("decode", 3)] = rank
        landed = self.receiver(
            decode=rank,
            stages=stages,
            landed=True,
            bootstrapped_by=(req.disagg_bootstrap_by, req.disagg_bootstrap_age_s),
        )
        for info in landed.bootstrap_infos:
            info["is_dummy"] = False
        landed.send_metadata(np.array([0], dtype=np.int32), aux_index=0)
        self.assertEqual([msg[0] for _, msg in self.wire].count(b"REBIND"), len(stages))
        handed_off = len(self.delivered)
        self.flush()
        for mgr in stages:
            self.assertEqual(mgr.deferred_bootstrap.rooms[1].endpoints, [("decode", 3)])
        self.assertEqual(
            [at for at, _ in self.delivered[handed_off:] if at == "tcp://decode:3"], []
        )
        self.assertEqual(ctrl.poll(100), 0)

    def test_prefill_failure_reaches_a_controller_bootstrapped_rank_at_its_rebind(self):
        ctrl, binder = self.controller()
        sender = self.sender()
        req = self.bootstrap_at_controller(binder)
        sender.abort()
        self.flush()
        failed = self.recv(ctrl)
        self.assertIs(binder.on_message(failed), req)
        self.assertFalse(req.disagg_landed)

        receiver = self.receiver(
            bootstrapped_by=(req.disagg_bootstrap_by, req.disagg_bootstrap_age_s)
        )
        self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
        # The prefill answers the REBIND with the room's failure, to the rank.
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Failed)
        self.assertEqual(ctrl.poll(100), 0)

    def enable_eager(self, *mgrs):
        for mgr in mgrs:
            mgr._eager_recompute_enabled = True
            mgr._eager_recompute_sends, mgr._eager_recompute_receives = {}, {}
            mgr._staging_handler = None
            mgr._wake_eager_recompute_worker = lambda: None
            mgr.submit_eager_recompute_work = lambda callback, *args: callback(*args)

    def landed_kv_then_void(self, rank, receiver):
        """The room's KV starts for ``receiver`` (on ``rank``), then the prefill
        voids it (eager recompute into room 9) and the protocol runs to BOUND.
        Returns every message delivered to the rank's endpoint, in order."""
        receiver.bootstrap_infos[0]["is_dummy"] = False
        receiver.send_metadata(np.array([0], dtype=np.int32), aux_index=0)
        msgs = [msg for _, msg in self.wire]
        self.wire.clear()
        self.receive_on_bootstrap_thread(self.prefill, *msgs)
        here = f"tcp://{rank.local_ip}:{rank.rank_port}"
        # What the transfer worker sent before the void, on the rank's socket.
        self.prefill._send_multipart_locked(here, [b"CHUNK_READY", b"1", b"0"])
        self.prefill._send_multipart_locked(here, [MooncakeKVManager.AUX_DATA_HEADER, b"1"])
        self.prefill.request_eager_recompute(1, 9)
        record = self.prefill._eager_recompute_sends[1]
        self.prefill._eager_advance_sender(1, record)
        self.flush()
        receiver.begin_eager_recompute()
        [(_, revoke)] = self.wire
        # REVOKE names the rank itself: DRAINED and BOUND go to its endpoint.
        self.assertEqual(revoke[2:4] + revoke[5:6], [rank.local_ip.encode(), str(rank.rank_port).encode(), b"REVOKE"])
        self.flush()
        self.prefill.install_eager_recompute_sender(1, 9, self.sender(room=9))
        self.prefill._eager_advance_sender(1, record)
        self.flush()
        rank._eager_advance_receiver(1, rank._eager_recompute_receives[1])
        fresh = self.receiver(room=9, decode=rank)
        self.flush()
        rank._eager_confirm_bound(fresh, 1)
        self.flush()
        self.prefill._eager_advance_sender(1, record)
        self.assertTrue(self.prefill.eager_recompute_bound(1, 9))
        return [self.kind(msg) for at, msg in self.delivered if at == here]

    @staticmethod
    def kind(msg):
        if msg[-1] == b"EAGER_RECOMPUTE":
            return next(f for f in msg if f in (b"REQUEST", b"DRAINED")).decode()
        return "AUX" if msg[0] == MooncakeKVManager.AUX_DATA_HEADER else msg[0].decode()

    def test_void_after_landing_on_a_nonzero_rank_stays_behind_its_kv(self):
        """Eager recompute after a controller landing: REQUEST and DRAINED reach
        the bound rank on the socket of the room's CHUNK_READY/AUX, behind them;
        the controller hears nothing after the readiness that placed the room."""
        ctrl, binder = self.controller()
        rank = self.manager("decode", 3)
        self.endpoints[("decode", 3)] = rank
        self.enable_eager(self.prefill, rank)
        sender = self.sender()
        req = self.bootstrap_at_controller(binder)
        sender.mark_prefill_complete()
        self.flush()
        self.assertIs(binder.on_message(self.recv(ctrl)), req)
        receiver = self.receiver(
            decode=rank,
            landed=True,
            bootstrapped_by=(req.disagg_bootstrap_by, req.disagg_bootstrap_age_s),
        )
        self.assertEqual(
            self.landed_kv_then_void(rank, receiver),
            ["CHUNK_READY", "AUX", "REQUEST", "DRAINED"],
        )
        self.assertEqual(ctrl.poll(100), 0)

    def test_void_before_the_rebind_reaches_the_rank_after_it(self):
        """The prefill voids a landed room before its rank's REBIND: the REQUEST
        sent to the controller is dropped there, and the prefill sends it to the
        rank once the REBIND names it."""
        ctrl, binder = self.controller()
        rank = self.manager("decode", 3)
        self.endpoints[("decode", 3)] = rank
        self.enable_eager(self.prefill, rank)
        sender = self.sender()
        req = self.bootstrap_at_controller(binder)
        sender.mark_prefill_complete()
        self.flush()
        self.assertIs(binder.on_message(self.recv(ctrl)), req)
        self.prefill.request_eager_recompute(1, 9)
        record = self.prefill._eager_recompute_sends[1]
        self.prefill._eager_advance_sender(1, record)
        self.flush()
        self.assertIsNone(binder.on_message(self.recv(ctrl)))
        self.assertEqual(binder.counts["dropped"], 1)

        self.receiver(
            decode=rank,
            landed=True,
            bootstrapped_by=(req.disagg_bootstrap_by, req.disagg_bootstrap_age_s),
        )
        self.flush()
        self.prefill._eager_advance_sender(1, record)
        [(at, request)] = self.wire
        self.assertEqual((at, self.kind(request)), ("tcp://decode:3", "REQUEST"))
        self.flush()
        self.assertIn(1, rank._eager_recompute_receives)
        self.assertEqual(ctrl.poll(100), 0)

    def test_rank_publishes_each_prefill_ranks_endpoints_once(self):
        published = []
        landing = DecodeLanding(send=published.append)
        other = self.manager("prefill", 3)
        for receiver, prefill_dp_rank in (
            # The controller already knows a landed or bootstrapped request's.
            (self.receiver(room=1, landed=True), 0),
            (self.receiver(room=2, bootstrapped_by=("ctrl:7", 0.0)), 0),
            (self.receiver(room=3, fan_in=2), 0),
            (self.receiver(room=4), 0),
            (self.receiver(room=5, stages=[other]), 1),
        ):
            landing.publish(receiver, prefill_dp_rank)

        def endpoints(prefill_dp_rank, endpoint, fan_in):
            return DecodeBootstrapEndpointsReq(
                bootstrap_addr="prefill:8998",
                prefill_dp_rank=prefill_dp_rank,
                endpoints=[endpoint],
                fan_in=fan_in,
                dp_size=1,
                follow_bootstrap_room=True,
            )

        self.assertEqual(
            published,
            [endpoints(0, ("prefill", 1), 2), endpoints(1, ("prefill", 3), 1)],
        )

    def test_fake_receiver_lands_per_room_and_rebound_at_once(self):
        def receiver(room, landed=False):
            r = FakeKVReceiver(self.decode, "fake:0", room)
            r.landed = landed
            r.init(0)
            return r

        with patch.object(fake_conn, "_FAKE_READY_DELAY_S", 60.0):
            pending = receiver(room=1)
            again = receiver(room=1)
            rebound = receiver(room=1, landed=True)
        self.assertEqual(pending.poll(), KVPoll.Bootstrapping)
        # The same room lands at the same offset on any rank.
        self.assertAlmostEqual(again.ready_at - pending.ready_at, 0.0, delta=0.5)
        self.assertEqual(rebound.poll(), KVPoll.WaitingForInput)
        pending.ready_at = time.monotonic() - 1
        self.assertEqual(pending.poll(), KVPoll.WaitingForInput)
        with patch.object(fake_conn, "_FAKE_TRANSFER_DELAY_S", 60.0):
            pending.send_metadata([])
        self.assertEqual(pending.poll(), KVPoll.WaitingForInput)
        pending.landed_at = time.monotonic() - 1
        self.assertEqual(pending.poll(), KVPoll.Success)

    def test_exhausted_optimistic_attempt_follows_allocation_policy(self):
        override = get_context().override_server_args(
            optimistic_prefill_attempts=1,
            disaggregation_decode_allocation_policy="prefill_complete",
        )
        override.install()
        self.addCleanup(override.restore)
        req = FakeReq(
            rid="retry",
            cache_request_handle=CacheRequestHandle(rid="retry", attempt_id=0),
            prefill_attempt_count=1,
            output_ids=[42],
            grammar=None,
            return_logprob=False,
            return_sampling_mask=False,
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
            prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
            waiting_queue=IndexedReqList(ListKind.WAITING),
            disagg_prefill_bootstrap_queue=SimpleNamespace(
                queue=IndexedReqList(ListKind.PD_BOOTSTRAP)
            ),
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            processed_tokens_counter=0,
            req_to_metadata_buffer_idx_allocator=Mock(),
        )
        launched = scheduler.prefill_launched_reqs
        with (
            patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
            patch("sglang.srt.disaggregation.prefill.release_kv_cache"),
        ):
            move([req], launched)
            SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                scheduler, req
            )
            self.assertEqual(list(scheduler.waiting_queue), [req])
            self.assertEqual(list(launched), [])
            self.assertEqual(list(scheduler.disagg_prefill_bootstrap_queue.queue), [])
            self.assertEqual(req.prefill_attempt_count, 2)
            self.assertEqual(list(req.output_ids), [])
            self.assertTrue(req.pending_bootstrap)
            self.assertEqual(req.storage_prefetch_retry_attempts, 0)
            self.assertEqual(req.storage_prefetch_last_match_len, 16)
            scheduler.req_to_metadata_buffer_idx_allocator.free.assert_not_called()

            with get_context().override_server_args(
                disaggregation_decode_allocation_policy="early"
            ):
                move([req], launched)
                SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                    scheduler, req
                )
            self.assertEqual(list(scheduler.waiting_queue), [])
            self.assertEqual(list(launched), [])
            self.assertEqual(
                list(scheduler.disagg_prefill_bootstrap_queue.queue), [req]
            )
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
            owner_list = None
            release_mm_inputs_on_abort = Req.release_mm_inputs_on_abort
            kv_sent_on_transfer_info = False

        req = _Req()
        req.rid = "retry-mm"
        req.cache_request_handle = CacheRequestHandle(rid="retry-mm", attempt_id=0)
        req.session = None
        req.multimodal_inputs = Mock()
        req.prefill_attempt_count = 0
        req.output_ids = [42]
        req.grammar = None
        req.return_logprob = False
        req.return_sampling_mask = False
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
            prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
            waiting_queue=IndexedReqList(ListKind.WAITING),
            disagg_prefill_bootstrap_queue=SimpleNamespace(queue=[]),
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            processed_tokens_counter=0,
        )
        move([req], scheduler.prefill_launched_reqs)
        with (
            patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
            patch("sglang.srt.disaggregation.prefill.release_kv_cache"),
        ):
            SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                scheduler, req
            )

        self.assertEqual(list(scheduler.waiting_queue), [req])
        self.assertIsNotNone(req.multimodal_inputs)
        req.multimodal_inputs.release_features.assert_not_called()
        scheduler.tree_cache.finish.assert_called_once_with(
            req.cache_request_handle, CacheRequestOutcome.ABORT
        )

    def test_chunked_prefill_does_not_yield_for_decode_admission(self):
        for policy in ("early", "prefill_complete"):
            for inflight_steps in (0, 1):
                with self.subTest(policy=policy, inflight_steps=inflight_steps):
                    override = get_context().override_server_args(
                        disaggregation_decode_allocation_policy=policy
                    )
                    override.install()
                    try:
                        req = Mock(
                            owner_list=None,
                            finished_reason=None,
                            to_finish=None,
                            prefix_len=0,
                            extend_end=64,
                            inflight_steps=inflight_steps,
                        )
                        scheduler = _ChunkedSlot(
                            chunked_reqs=IndexedReqList(ListKind.CHUNKED),
                            tree_cache=Mock(),
                            check_bootstrap=Mock(return_value=False),
                            has_bootstrapped_waiting_req=Mock(return_value=True),
                            optimistic_release_and_requeue=Mock(),
                            prefill_launched_reqs=KeyedReqList(
                                ListKind.PREFILL_LAUNCHED
                            ),
                        )
                        move([req], scheduler.chunked_reqs)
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
                            # With a step in flight, it is requeued once processed.
                            launched = scheduler.prefill_launched_reqs
                            self.assertEqual(
                                scheduler.optimistic_release_and_requeue.call_args_list,
                                [] if inflight_steps else [call(req)],
                            )
                            self.assertEqual(list(launched), [req])
                    finally:
                        override.restore()

    def inflight_scheduler(self, reqs):
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler.disaggregation_mode = DisaggregationMode.PREFILL
        scheduler.transfer_backend = TransferBackend.MOONCAKE
        scheduler.tree_cache = Mock()
        scheduler.scheduler_stage_metrics = None
        scheduler.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        move(reqs, scheduler.disagg_prefill_transfer_queue)
        scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = object()
        scheduler.output_streamer = Mock()
        scheduler.send_kv = Mock()
        enter_scope(
            self,
            # Single rank: the TP/CP reduction is the identity.
            patch(
                "sglang.srt.disaggregation.utils._all_reduce_polls",
                side_effect=lambda polls, group: polls,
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
        req = FakeReq(
            rid="parked",
            disagg_kv_sender=sender,
            pending_bootstrap=True,
            prefill_attempt_count=1,
            skip_radix_cache_insert=False,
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
        self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [req])
        scheduler.send_kv.assert_not_called()
        # This is the existing metadata-received transition, not readiness.
        self.prefill.update_status(1, KVPoll.WaitingForInput)
        self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
        scheduler.send_kv.assert_called_once_with(req)
        self.assertFalse(req.pending_bootstrap)

    def receive_on_bootstrap_thread(self, mgr, *msgs):
        """Run ``mgr``'s bootstrap thread over ``msgs`` in one pass, then stop it."""
        pending = list(msgs)

        def recv_multipart():
            msg = pending.pop(0)
            mgr._stopped = not pending
            return msg

        mgr.server_socket = SimpleNamespace(recv_multipart=recv_multipart)
        mgr._stopped = False
        mgr._worker_threads = []
        mgr.is_mla_backend = False
        mgr.start_prefill_thread()
        mgr._worker_threads[0].join(5)
        self.assertFalse(mgr._worker_threads[0].is_alive())

    def transfer_queue_puts(self, mgr):
        """Each chunk queued for ``mgr``'s transfer worker, with its thread."""
        puts = []
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.enable_all_cp_ranks_for_transfer = False
        mgr.transfer_queues = [
            SimpleNamespace(
                put=lambda chunk: puts.append((chunk, threading.current_thread()))
            )
        ]
        return puts

    def scheduler_with_parked_req(self, sender):
        """A parked request and the scheduler that builds its last send."""
        req = FakeReq(
            rid="parked",
            disagg_kv_sender=sender,
            pending_bootstrap=True,
            return_routed_experts=False,
            finished_reason=None,
            bootstrap_host=FAKE_BOOTSTRAP_HOST,
            finish_outside_step=Mock(),
            return_logprob=False,
            origin_input_ids=[1, 2],
            metadata_buffer_index=0,
            time_stats=Mock(),
        )
        scheduler = self.inflight_scheduler([req])
        bootstrap_queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        bootstrap_queue.scheduler = SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(page_size=1)
        )
        scheduler.disagg_prefill_bootstrap_queue = bootstrap_queue
        scheduler.send_kv = Mock(
            side_effect=lambda r: r.disagg_kv_sender.send(
                np.arange(len(r.origin_input_ids), dtype=np.int32)
            )
        )
        return scheduler, req

    def test_send_on_transfer_info_is_queued_on_the_bootstrap_thread(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        puts = self.transfer_queue_puts(self.prefill)
        scheduler, req = self.scheduler_with_parked_req(sender)
        scheduler.send_kv_on_transfer_info(req)
        sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        self.assertEqual(puts, [])
        self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
        self.assertTrue(req.pending_bootstrap)

        self.receive_on_bootstrap_thread(self.prefill, TRANSFER_INFO)
        [(chunk, thread)] = puts
        self.assertTrue(chunk.is_last_chunk)
        self.assertIsNot(thread, threading.current_thread())
        self.assertEqual(self.prefill.send_counts(1), (1, 0))

        # The step boundary only finishes the bootstrap; it sends nothing.
        self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
        self.assertFalse(req.pending_bootstrap)
        req.time_stats.set_bootstrap_done_time.assert_called_once_with()
        scheduler.send_kv.assert_called_once_with(req)
        self.assertEqual(len(puts), 1)

    def test_parked_prefill_reclaims_only_one_slot(self):
        reqs = [Req(str(i), "", [1], SamplingParams()) for i in range(2)]
        for i, req in enumerate(reqs):
            req.pending_bootstrap = True
            req.disagg_kv_sender = self.sender(room=i + 1)
        scheduler = self.inflight_scheduler(reqs)
        scheduler.prefill_admission_no_token = False
        pool = scheduler.req_to_token_pool = ReqToTokenPool(2, 2, "cpu", False)
        pool.alloc(reqs)
        waiting = scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(queue=[])
        # The requeue frees the request's slot and moves it to the waiting queue.
        scheduler.optimistic_release_and_requeue = Mock(
            side_effect=lambda req: (pool.free(req), move([req], waiting, at=0))
        )
        with get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        ):
            scheduler.process_disagg_prefill_transfer_queue()
            self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), reqs)

            move([FakeReq(rid="waiting")], waiting)
            scheduler.process_disagg_prefill_transfer_queue()
            self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), reqs[1:])
            self.assertEqual(pool.available_size(), 1)

            scheduler.process_disagg_prefill_transfer_queue()
            scheduler.optimistic_release_and_requeue.assert_called_once_with(reqs[0])

    def mm_req(self, rid, *, sent, session=None):
        req = Req(rid, "", [1], SamplingParams())
        req.session = session
        req.multimodal_inputs = Mock()
        req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        req.time_stats = Mock()
        req.disagg_kv_sender = FakeKVSender(self.prefill, "fake:0", 0)
        if sent:
            req.disagg_kv_sender.send([])
        return req

    def drain_transfer_queue(self, reqs):
        scheduler = self.inflight_scheduler(reqs)
        scheduler.request_retirer = release_only_retirer(scheduler.tree_cache)
        scheduler.req_to_metadata_buffer_idx_allocator = Mock()
        scheduler._release_mm_inputs = MethodType(
            Scheduler._release_mm_inputs, scheduler
        )
        return scheduler.process_disagg_prefill_transfer_queue()

    def test_pp_prefill_room_succeeds_only_after_every_stage(self):
        stages = self.pp_stages(2)
        senders = [MooncakeKVSender(mgr, "prefill:8998", 1) for mgr in stages]
        receiver = self.receiver(stages=stages)
        self.flush()
        # Stage 0 finishes the last chunk first; its readiness alone admits the room.
        senders[0].mark_prefill_complete()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        stages[0].conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        senders[0].clear()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        # The last stage's readiness can trail stage 0's Success, never its own.
        senders[1].mark_prefill_complete()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        stages[1].conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        senders[1].clear()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)

    def mock_pp_sync(self):
        """Every stage's PP poll sync returns PP0's last payload; self.pp_syncs
        records the syncing ranks."""
        polls_from_stage0 = []
        self.pp_syncs = []

        def sync_polls(polls, pp_group, pp_rank, pp_size, send_window, p2p_tag):
            self.pp_syncs.append(pp_rank)
            if pp_rank == 0:
                polls_from_stage0.append(polls)
            return polls_from_stage0[-1]

        enter_scope(
            self,
            patch(
                "sglang.srt.disaggregation.utils.pp_sync_polls", side_effect=sync_polls
            ),
        )
        enter_scope(
            self,
            patch(
                "sglang.srt.disaggregation.utils._all_reduce_polls",
                side_effect=lambda polls, group: polls,
            ),
        )

    def pp_parked_schedulers(self, senders, queued_senders=None, waiting=False):
        """One scheduler per PP stage, each holding the same pending request,
        parked or, if ``waiting``, in the waiting queue, and, if given, the same
        request in the bootstrap queue."""
        self.mock_pp_sync()

        def finalize(req):
            req.pending_bootstrap = False
            return True

        schedulers = []
        for pp_rank, sender in enumerate(senders):
            req = FakeReq(
                rid="pending",
                disagg_kv_sender=sender,
                pending_bootstrap=True,
                to_finish=None,
                finished_reason=None,
            )
            scheduler = self.inflight_scheduler([] if waiting else [req])
            scheduler.pp_group = None
            scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
            if waiting:
                move([req], scheduler.waiting_queue)
            # Like the real handler, whose retirer takes it out of its list.
            scheduler.handle_bootstrap_failure = Mock(
                side_effect=leaving_retirer().release
            )
            queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
            queue.queue = IndexedReqList(ListKind.PD_BOOTSTRAP)
            if queued_senders is not None:
                move(
                    [
                        FakeReq(
                            rid="queued",
                            disagg_kv_sender=queued_senders[pp_rank],
                            pending_bootstrap=True,
                            to_finish=None,
                            finished_reason=None,
                            prefill_attempt_count=0,
                            is_retracted=False,
                            metadata_buffer_index=0,
                            time_stats=MagicMock(),
                        )
                    ],
                    queue.queue,
                )
            queue.pp_rank, queue.pp_size = pp_rank, len(senders)
            queue.pp_poll_send_window = PPSyncSendWindow(rounds=len(senders))
            queue.room_waiters = IndexedReqList(ListKind.PD_ROOM_WAITERS)
            scheduler.processed_tokens_counter = 0
            queue.scheduler = scheduler
            queue.scheduler_stage_metrics = None
            queue.finalize_bootstrap = Mock(side_effect=finalize)
            scheduler.disagg_prefill_bootstrap_queue = queue
            schedulers.append(scheduler)
        return schedulers

    def pp_step(self, schedulers):
        """One PP loop iteration's bootstrap step, in PP rank order."""
        syncs = []
        for scheduler in schedulers:
            self.pp_syncs.clear()
            SchedulerPPMixin.process_bootstrapped_queue(scheduler)
            syncs.append(len(self.pp_syncs))
        # Later stages consume PP0's syncs in order, so every stage must sync as
        # often as PP0; pp_poll_send_window is sized for at most once.
        self.assertIn(syncs, ([0] * len(schedulers), [1] * len(schedulers)))

    def test_pp_stages_finalize_parked_prefill_on_consensus_only(self):
        """Finalizing re-checkpoints the radix cache, so a stage acting on its own
        poll would schedule against a different cache than the other stages."""
        stages = self.pp_stages(2)
        senders = [MooncakeKVSender(mgr, "prefill:8998", 1) for mgr in stages]
        queued = [MooncakeKVSender(mgr, "prefill:8998", 2) for mgr in stages]
        schedulers = self.pp_parked_schedulers(senders, queued_senders=queued)
        reqs = [scheduler.disagg_prefill_transfer_queue[0] for scheduler in schedulers]
        # Decode destinations reach the last stage first.
        stages[1].update_status(1, KVPoll.WaitingForInput)
        self.wait_until(
            lambda: (
                stages[0].request_status.collect(1)
                == [KVPoll.Bootstrapping, KVPoll.WaitingForInput]
            )
        )
        self.pp_step(schedulers)
        for scheduler, req in zip(schedulers, reqs):
            scheduler.send_kv.assert_not_called()
            self.assertTrue(req.pending_bootstrap)
            # The queued request is admitted on the same shared poll.
            self.assertEqual([r.rid for r in scheduler.waiting_queue], ["queued"])
            self.assertEqual(list(scheduler.disagg_prefill_bootstrap_queue.queue), [])
        stages[0].update_status(1, KVPoll.WaitingForInput)
        self.wait_until(
            lambda: (
                stages[0].request_status.collect(1)
                == [KVPoll.WaitingForInput, KVPoll.WaitingForInput]
            )
        )
        self.pp_step(schedulers)
        for scheduler, req in zip(schedulers, reqs):
            scheduler.send_kv.assert_called_once_with(req)
            self.assertFalse(req.pending_bootstrap)
            self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [req])

    def test_pp_stage_local_bootstrap_failure_drops_parked_prefill_everywhere(self):
        stages = self.pp_stages(2)
        senders = [MooncakeKVSender(mgr, "prefill:8998", 1) for mgr in stages]
        schedulers = self.pp_parked_schedulers(senders)
        reqs = [scheduler.disagg_prefill_transfer_queue[0] for scheduler in schedulers]
        # Decode's cancellation reached the last stage only.
        senders[1].abort()
        self.wait_until(lambda: stages[0].request_status.collect(1)[1] == KVPoll.Failed)
        self.pp_step(schedulers)
        for scheduler, req in zip(schedulers, reqs):
            scheduler.handle_bootstrap_failure.assert_called_once_with(req)
            self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [])
            scheduler.send_kv.assert_not_called()

    def test_pp_stage_local_bootstrap_failure_drops_waiting_prefill_everywhere(self):
        """Under PP no stage-local poll may drop a waiting request, so without the
        consensus one whose decode peer gave up is prefilled in full first."""
        stages = self.pp_stages(2)
        senders = [MooncakeKVSender(mgr, "prefill:8998", 1) for mgr in stages]
        schedulers = self.pp_parked_schedulers(senders, waiting=True)
        reqs = [scheduler.waiting_queue[0] for scheduler in schedulers]
        senders[1].abort()
        self.wait_until(lambda: stages[0].request_status.collect(1)[1] == KVPoll.Failed)
        self.pp_step(schedulers)
        for scheduler, req in zip(schedulers, reqs):
            scheduler.handle_bootstrap_failure.assert_called_once_with(req)
            self.assertEqual(list(scheduler.waiting_queue), [])

    def test_pp_release_leaves_parked_prefill_to_consensus(self):
        """The release poll waits until every stage concludes, so with one stage
        failed and another ready it would finalize and send a parked request
        that the consensus poll fails."""
        stages = self.pp_stages(2)
        senders = [MooncakeKVSender(mgr, "prefill:8998", 1) for mgr in stages]
        stages[0].update_status(1, KVPoll.WaitingForInput)
        senders[1].abort()
        self.wait_until(
            lambda: (
                stages[0].request_status.collect(1)
                == [KVPoll.WaitingForInput, KVPoll.Failed]
            )
        )
        self.assertEqual(senders[0].poll_pp_release(), KVPoll.WaitingForInput)
        self.mock_pp_sync()
        req = FakeReq(rid="parked", disagg_kv_sender=senders[0], pending_bootstrap=True)
        scheduler = self.inflight_scheduler([req])
        scheduler.handle_bootstrap_failure = Mock()
        with get_parallel().override(pp_size=2):
            self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
        self.assertEqual(self.pp_syncs, [])
        scheduler.handle_bootstrap_failure.assert_not_called()
        scheduler.send_kv.assert_not_called()
        self.assertTrue(req.pending_bootstrap)
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [req])

    def test_pp_consensus_fails_when_stages_order_requests_differently(self):
        """Stages holding as many requests as PP0 per queue, or in total, but in
        another order or split would otherwise apply PP0's polls to other
        requests; each stage re-sorts its waiting queue on its own."""
        a, b = (
            SimpleNamespace(
                bootstrap_room=room, poll_pp_consensus=lambda: KVPoll.Bootstrapping
            )
            for room in (1, 2)
        )
        self.mock_pp_sync()
        groups = dict(
            attn_cp_cpu_group=None,
            attn_tp_cpu_group=None,
            pp_group=None,
            pp_size=2,
            pp_poll_send_window=PPSyncSendWindow(rounds=2),
            p2p_tag=P2PTag.DISAGG_BOOTSTRAP_PP_SYNC,
        )
        self.assertEqual(
            poll_and_all_reduce_prefill_pp_sections([[a, b], []], pp_rank=0, **groups),
            [[KVPoll.Bootstrapping] * 2, []],
        )
        for label, sections in (("reordered", [[b, a], []]), ("split", [[a], [b]])):
            with self.subTest(label):
                with self.assertRaisesRegex(AssertionError, "PP stages disagree"):
                    poll_and_all_reduce_prefill_pp_sections(
                        sections, pp_rank=1, **groups
                    )

    def test_pp_chunked_prefill_ignores_stage_local_bootstrap_failure(self):
        """Releasing a chunked request on one stage's poll desynchronizes the PP
        stages, which keep scheduling its next chunk."""
        for pp_size in (1, 2):
            with self.subTest(pp_size=pp_size):
                sender = self.sender(room=pp_size)
                sender.abort()
                req = SimpleNamespace(
                    rid="chunked", disagg_kv_sender=sender, pending_bootstrap=True
                )
                scheduler = self.inflight_scheduler([])
                scheduler.handle_bootstrap_failure = Mock()
                with get_parallel().override(pp_size=pp_size):
                    self.assertFalse(scheduler.check_bootstrap(req))
                self.assertEqual(
                    scheduler.handle_bootstrap_failure.call_count, int(pp_size == 1)
                )

    def test_recompute_waits_in_bootstrap_queue_until_room_release(self):
        """A retraction recompute that reaches prefill before it released the
        room's previous request would fail to open the room as a duplicate."""
        table = self.prefill.deferred_bootstrap
        owner = object()
        table.open(1, owner)
        table.register(1, DECODE)
        table.complete(1, owner)
        table.conclude(1)
        queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        queue.kv_manager = SimpleNamespace(deferred_bootstrap=table)
        queue.queue = IndexedReqList(ListKind.PD_BOOTSTRAP)
        queue.room_waiters = IndexedReqList(
            ListKind.PD_ROOM_WAITERS, req_of=lambda waiter: waiter[0]
        )
        queue._check_if_req_exceed_kv_capacity = Mock(return_value=False)
        queue.create_sender = Mock()
        req = SimpleNamespace(
            owner_list=None,
            to_finish=None,
            finished_reason=None,
            bootstrap_host="prefill",
            bootstrap_room=1,
        )
        queue.add(req, 8)
        queue.admit_room_waiters()
        queue.create_sender.assert_not_called()
        self.assertEqual(list(queue.queue), [])
        table.close(1, owner, success=True)
        queue.admit_room_waiters()
        queue.create_sender.assert_called_once_with(req, 8)
        self.assertEqual((list(queue.queue), list(queue.room_waiters)), ([req], []))

    def test_success_reaches_decode_before_release_and_resume_waits(self):
        """The transfer worker tells decode at once. A retraction resume that
        registers before prefill released the room is carried over to the room's
        next request rather than attached to the finished one, and no second
        Success can admit it early."""
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)
        receiver.clear()
        new_receiver = self.receiver()
        self.flush()
        table = self.prefill.deferred_bootstrap
        self.assertTrue(table.awaits_release(1))
        self.assertEqual(sender.poll(), KVPoll.Success)
        sender.clear()
        sender.clear()
        self.assertFalse(table.awaits_release(1))
        self.assertEqual(list(self.wire), [])
        self.assertEqual(new_receiver.poll(), KVPoll.Bootstrapping)
        new_sender = self.sender()
        new_sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(new_receiver.poll(), KVPoll.WaitingForInput)

    def test_prefill_abort_after_worker_success_leaves_decode_alone(self):
        """Decode already heard Success, so an abort of the request on prefill
        during the worker's cleanup must neither send decode Failed for the room
        nor cancel decode's retraction resume that registered meanwhile."""
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)
        receiver.clear()
        new_receiver = self.receiver()
        self.flush()
        # After the worker's cleanup the abort would leave the room Success.
        self.prefill._staging_outstanding[1] = 0
        sender.abort()
        self.prefill._staging_outstanding.pop(1)
        self.assertEqual(sender.poll(), KVPoll.Failed)
        with self.assertRaises(KVTransferError):
            sender.failure_exception()
        self.assertEqual(list(self.wire), [])
        new_sender = self.sender()
        new_sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(new_receiver.poll(), KVPoll.WaitingForInput)

    def _run_last_chunk_through_worker(self, during_cleanup, mgr=None):
        """Run room 1's last chunk through mgr's (default: stage 0's) Mooncake
        transfer worker, calling during_cleanup() after its writes and Success,
        inside its room cleanup."""
        mgr = mgr or self.prefill
        if not isinstance(mgr._staging_outstanding, defaultdict):
            mgr._staging_outstanding = defaultdict(int)
        mgr.session_lock = threading.Lock()
        mgr.failed_sessions = set()
        mgr.state_layout_rejections = {}
        mgr.state_strides_validated = set()
        mgr.enable_deferred_decode_kv_release = True
        mgr.decode_kv_args_table = {
            "session": SimpleNamespace(
                requires_dcp_relayout=False, dst_aux_ptrs=[], dst_aux_item_lens=None
            )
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

        def pop(room, default=None):
            # The worker has finished writes and decremented its counter, but
            # is still deleting room-indexed state.
            self.assertEqual(mgr._staging_outstanding[room], 0)
            during_cleanup()
            cleanup_observed.append(room)

        mgr.req_to_decode_prefix_len = SimpleNamespace(pop=pop)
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
        mgr.req_to_decode_prefix_len = {}

    def test_release_waits_for_worker_cleanup(self):
        """Decode hears Success from the worker before its room cleanup, but
        prefill's sender, whose release lets a recompute open the room, reports
        Success only after it."""
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()

        def during_cleanup():
            self.assertEqual(sender.poll(), KVPoll.Transferring)
            self.flush()
            self.assertEqual(receiver.poll(), KVPoll.Success)

        self._run_last_chunk_through_worker(during_cleanup)
        self.assertEqual(sender.poll(), KVPoll.Success)
        sender.clear()
        self.assertEqual(list(self.wire), [])

    def test_abort_after_success_still_waits_for_worker_cleanup(self):
        """An abort after the worker's Success caches Failed, but the room stays
        held until the worker's room-keyed cleanup ends; a recompute reusing it
        would otherwise lose the transfer state the old worker still erases."""
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()

        def during_cleanup():
            sender.abort()
            self.assertEqual(sender.poll(), KVPoll.Transferring)

        self._run_last_chunk_through_worker(during_cleanup)
        self.assertEqual(sender.poll(), KVPoll.Failed)
        with self.assertRaises(KVTransferError):
            sender.failure_exception()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)

    def pp_concluded_room(self, stage0_success=True):
        """Room 1 on two PP stages, both bootstrapped and prefilled; stage 0's
        worker has sent Success and cleaned up if ``stage0_success``."""
        stages = self.pp_stages(2)
        senders = [MooncakeKVSender(mgr, "prefill:8998", 1) for mgr in stages]
        receiver = self.receiver(stages=stages)
        self.flush()
        for sender in senders:
            sender.mark_prefill_complete()
        self.flush()
        if stage0_success:
            stages[0].conclude_transfer(
                bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
            )
        return stages, senders, receiver

    def abort_on_every_stage(self, stages, senders):
        for sender in senders:
            sender.abort()
        self.wait_until(lambda: stages[0].request_status.collect(1)[1] == KVPoll.Failed)

    def test_pp_abort_after_success_waits_for_every_stage_worker_cleanup(self):
        """An abort after stage 0's Success and cleanup leaves stage 0 Success but
        fails a later stage still in its room cleanup; stage 0 releases the room
        for every stage, so it waits for that cleanup."""
        stages, senders, receiver = self.pp_concluded_room()

        def during_cleanup():
            self.abort_on_every_stage(stages, senders)
            self.assertEqual(stages[0].request_status[1], KVPoll.Success)
            self.assertEqual(senders[0].poll_pp_release(), KVPoll.Transferring)

        self._run_last_chunk_through_worker(during_cleanup, stages[1])
        self.wait_until(lambda: senders[0].poll_pp_release() == KVPoll.Failed)
        for sender in senders:
            with self.assertRaises(KVTransferError):
                sender.failure_exception()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)

    def test_pp_abort_during_stage0_cleanup_waits_for_a_stage_yet_to_conclude(self):
        """Stage 0's abort during its own room cleanup caches Failed. Once that
        cleanup ends, the release still waits for a later stage whose worker has
        not taken its last chunk: it may commit Success before its own abort."""
        stages, senders, _ = self.pp_concluded_room()
        stages[0]._add_staging_outstanding(1, 0)
        senders[0].abort()
        self.assertEqual(senders[0].conclude_state, KVPoll.Failed)
        stages[0]._pop_staging_outstanding(1)
        self.assertNotIn(
            stages[0].request_status.collect(1)[1], (KVPoll.Success, KVPoll.Failed)
        )
        self.assertEqual(senders[0].poll_pp_release(), KVPoll.Transferring)
        senders[1].abort()
        self.wait_until(lambda: stages[0].request_status.collect(1)[1] == KVPoll.Failed)
        self.assertEqual(senders[0].poll_pp_release(), KVPoll.Failed)

    def test_pp_abort_after_success_skips_a_stage_whose_last_chunk_was_dropped(self):
        """A stage that failed before its worker took the last chunk holds
        nothing, so the abort's release does not wait for it."""
        stages, senders, _ = self.pp_concluded_room()
        stage = stages[1]
        stage.disaggregation_mode = DisaggregationMode.PREFILL
        # A destination and a queue, so only the Failed status drops the chunk.
        stage.transfer_infos[1] = {"decode:1234": Mock()}
        stage.transfer_queues = [Mock()]
        stage.record_failure(1, "decode session failed")
        stage.update_status(1, KVPoll.Failed)
        stage.add_transfer_request(1, [], slice(0, 0), True, aux_index=0)
        stage.transfer_queues[0].put.assert_not_called()
        self.abort_on_every_stage(stages, senders)
        self.assertEqual(senders[0].poll_pp_release(), KVPoll.Failed)

    def test_pp_abort_before_stage0_success_releases_at_once(self):
        """Without stage 0's Success decode cannot recompute into the room, so
        an abort releases it at once, even during a later stage's cleanup."""
        stages, senders, receiver = self.pp_concluded_room(stage0_success=False)

        def during_cleanup():
            self.abort_on_every_stage(stages, senders)
            self.assertEqual(senders[0].poll_pp_release(), KVPoll.Failed)

        self._run_last_chunk_through_worker(during_cleanup, stages[1])
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Failed)

    def test_failure_racing_worker_success_is_decodes_only_notice(self):
        """An abort landing between the worker's Success decision and its commit
        fails the room; decode must then hear Failed, never Success."""
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        table = self.prefill.deferred_bootstrap
        commit = table.conclude

        def abort_first(room):
            sender.abort()
            return commit(room)

        table.conclude = abort_first
        send = Mock(wraps=self.prefill.send_kv_status_message)
        self.prefill.send_kv_status_message = send
        # The worker counts its chunk at dequeue, before it concludes.
        self.prefill._staging_outstanding[1] = 1
        self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        self.assertEqual(
            [call.kwargs["status"] for call in send.call_args_list], [KVPoll.Failed]
        )
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Failed)

    def test_decode_abort_racing_worker_success_fails_the_request(self):
        """Decode's ABORT arriving after the worker cached Success but before
        its commit wins the room. Both ABORT handlers skip a Success room, so
        prefill must still release the request as failed, not as Success."""
        sender = self.sender()
        self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.enable_deferred_decode_kv_release = True
        table = self.prefill.deferred_bootstrap
        commit = table.conclude
        abort = [b"ABORT", b"1", b"decode", b"2"]

        def decode_abort_first(room):
            self.assertEqual(self.prefill.request_status[room], KVPoll.Success)
            # Prefill's receive path: the room table, then Mooncake's handler.
            if not self.prefill._handle_bootstrap_message(abort):
                self.prefill._handle_abort_notification(abort)
            return commit(room)

        table.conclude = decode_abort_first
        status = self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        self.assertEqual(status, KVPoll.Failed)
        self.assertEqual(list(self.wire), [])
        self.assertEqual(sender.poll(), KVPoll.Failed)
        with self.assertRaises(KVTransferError):
            sender.failure_exception()
        self.assertTrue(table.rooms[1].failed)

    def test_recompute_http_error_after_success_before_retirement_is_ignored(self):
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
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

    def early_prefill_manager(self, port=1):
        mgr = self.manager("prefill", port)
        mgr.defer_decode_allocation = False
        mgr.deferred_bootstrap = None
        mgr._staging_outstanding = defaultdict(int)
        return mgr

    def early_sender(self, mgr, room=1):
        with get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        ):
            sender = MooncakeKVSender(mgr, "prefill:8998", room)
        mgr.update_status(room, KVPoll.WaitingForInput)
        return sender

    def conclude_success(self, mgr, room=1):
        mgr.conclude_transfer(
            bootstrap_room=room,
            status=KVPoll.Success,
            targets=[("decode", 2)],
        )

    def test_abort_after_drained_success_keeps_success(self):
        """An abort after the transfer drained must not turn Success into Failed."""
        mgr = self.early_prefill_manager()
        sender = self.early_sender(mgr)
        self.conclude_success(mgr)
        sender.abort()
        self.assertEqual(mgr.request_status.get(1), KVPoll.Success)
        self.assertNotIn(1, mgr.failure_records)
        self.assertEqual(sender.poll(), KVPoll.Success)

    def test_abort_with_deferred_chunk_outstanding_fails(self):
        """Success is provisional while an earlier deferred chunk can still fail."""
        mgr = self.early_prefill_manager()
        sender = self.early_sender(mgr)
        mgr._staging_outstanding[1] = 2
        self.conclude_success(mgr)
        mgr._staging_outstanding[1] -= 1
        sender.abort()
        mgr._staging_outstanding[1] -= 1
        self.assertEqual(mgr.request_status.get(1), KVPoll.Failed)
        self.assertEqual(sender.poll(), KVPoll.Failed)

    def test_abort_after_deferred_chunk_drains_keeps_success(self):
        """Success becomes final when a deferred chunk drains after the last chunk."""
        mgr = self.early_prefill_manager()
        sender = self.early_sender(mgr)
        mgr._staging_outstanding[1] = 2
        self.conclude_success(mgr)
        mgr._staging_outstanding[1] -= 2
        sender.abort()
        self.assertEqual(mgr.request_status.get(1), KVPoll.Success)

    def test_abort_while_last_chunk_is_still_counted_keeps_failed(self):
        """The sender cannot tell the concluding chunk's count from a deferred chunk."""
        mgr = self.early_prefill_manager()
        sender = self.early_sender(mgr)
        mgr._staging_outstanding[1] = 1
        self.conclude_success(mgr)
        sender.abort()
        mgr._staging_outstanding[1] -= 1
        self.assertEqual(mgr.request_status.get(1), KVPoll.Failed)
        self.assertEqual(sender.poll(), KVPoll.Failed)

    def test_split_rank_abort_concludes_failed_on_both_ranks(self):
        """Ranks that disagree on an abort must both clear the room after consensus."""
        landed, failed = self.early_prefill_manager(1), self.early_prefill_manager(3)
        landed_sender = self.early_sender(landed)
        failed_sender = self.early_sender(failed)
        self.conclude_success(landed)
        landed_sender.abort()
        failed_sender.abort()
        self.assertEqual(landed_sender.poll(), KVPoll.Success)
        self.assertEqual(failed_sender.poll(), KVPoll.Failed)

        with self.assertRaises(KVTransferError) as landed_error:
            landed_sender.failure_exception()
        with self.assertRaises(KVTransferError) as failed_error:
            failed_sender.failure_exception()
        self.assertTrue(landed_error.exception.is_from_another_rank)
        self.assertFalse(failed_error.exception.is_from_another_rank)
        for mgr in (landed, failed):
            self.assertNotIn(1, mgr.request_status)
            self.assertNotIn(1, mgr.failure_records)

    def test_abort_during_deferred_worker_cleanup_fails_the_room(self):
        """With deferred allocation a zero entry means the worker is still cleaning
        up and poll reports Transferring, so an abort lands; decode keeps the
        Success the worker sent."""
        sender, receiver = self.sender(), self.receiver()
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.prefill.conclude_transfer(
            bootstrap_room=1, status=KVPoll.Success, targets=[DECODE]
        )
        self.prefill._staging_outstanding[1] = 0
        self.assertEqual(sender.poll(), KVPoll.Transferring)
        sender.abort()
        self.prefill._staging_outstanding.pop(1)
        self.assertEqual(sender.poll(), KVPoll.Failed)
        sender.clear()
        self.flush()
        self.assertEqual(receiver.poll(), KVPoll.Success)

    def test_worker_survives_a_room_cleared_between_its_cleanup_status_reads(self):
        """An abort that lands during worker cleanup lets the scheduler clear the
        room while the worker is still reading its status."""
        from sglang.srt.disaggregation.common.conn import KVTransferError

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
            "session": SimpleNamespace(
                requires_dcp_relayout=False, dst_aux_ptrs=[], dst_aux_item_lens=None
            )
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
        steps = []

        def scheduler_clears_once():
            # The scheduler polls Failed and clears the room after the worker's
            # next status read.
            if steps == ["aborted"]:
                steps.append("cleared")
                with self.assertRaises(KVTransferError):
                    sender.failure_exception()

        class Statuses(dict):
            def get(table, room, default=None):
                status = dict.get(table, room, default)
                scheduler_clears_once()
                return status

        mgr.request_status = Statuses(mgr.request_status)
        check_status, note_send_finished = mgr.check_status, mgr.note_send_finished

        def check_then_clear(room):
            status = check_status(room)
            scheduler_clears_once()
            return status

        def abort_after_uncount(room, record=None):
            note_send_finished(room, record)
            self.assertEqual(mgr._staging_outstanding[room], 0)
            sender.abort()
            steps.append("aborted")

        mgr.check_status = check_then_clear
        mgr.note_send_finished = abort_after_uncount
        chunk = TransferKVChunk(
            room=1,
            index_slice=slice(0, 0),
            prefill_kv_indices=[],
            is_last_chunk=True,
            state_indices=None,
            prefill_aux_index=0,
        )
        mgr.transfer_worker(Mock(get=Mock(side_effect=[chunk, None])), None)
        self.assertEqual(steps, ["aborted", "cleared"])
        self.assertNotIn(1, mgr._staging_outstanding)
        self.assertNotIn(1, mgr.request_status)


if __name__ == "__main__":
    unittest.main()
