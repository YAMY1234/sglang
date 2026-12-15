"""PD decode: requests whose KV has arrived keep moving while a retracted request waits,
and with SGLANG_DISAGG_DECODE_OUTPUT_RESERVE admission reserves each request's remaining
output, so decode growth never outruns the pool; with SGLANG_ENABLE_DISAGG_DECODE_YIELD
at-rest KV kept outside the allocator gives way before decode waits.

Drives the real decode-side queues (admission, transfer polling, prebuilt batches,
retraction and resume) on CPU; only the KV transport and the model forward are stubbed.
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode import (
    DecodeLateBindStats,
    DecodeOutputReserve,
    DecodePreallocQueue,
    DecodeReqToTokenPool,
    DecodeRequest,
    DecodeTransferQueue,
    SchedulerDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.utils import (
    MetadataBuffers,
    ReqToMetadataIdxAllocator,
    TransferBackend,
)
from sglang.srt.environ import envs
from sglang.srt.managers.load_snapshot import DisaggregationMetrics, LoadSnapshot
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.new_token_ratio_tracker import (
    NewTokenRatioTracker,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.static_kv_storage import StaticPoolShape, kv_storage_of
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context, get_disagg
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_override

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

SMALL_POOL = 16384
ROWS = 16
EOS = 0
TOKEN = 7


def _make_req(rid, prompt_len, max_new_tokens, *, room=0, ignore_eos=False):
    sampling_params = SamplingParams(
        max_new_tokens=max_new_tokens, temperature=0.0, ignore_eos=ignore_eos
    )
    sampling_params.normalize(None)
    return Req(
        rid,
        "",
        array("q", [TOKEN] * prompt_len),
        sampling_params,
        eos_token_ids={EOS},
        bootstrap_host="127.0.0.1",
        bootstrap_port=8998,
        bootstrap_room=room,
        disagg_mode=DisaggregationMode.DECODE,
        vocab_size=16,
    )


class _AtRestHold:
    """Stands in for an at-rest KV keeper (Atrium): pages it took from the pool and
    gives back from the tail on demand, none while pinned (a copy still reads them)."""

    def __init__(self, allocator, tokens):
        self.allocator = allocator
        self.held = allocator.alloc(tokens)
        self.pinned = False
        # Tokens it counts as reclaimable but cannot free (a keeper's miscount).
        self.undeliverable = 0
        self.reclaims = []
        self.admissions = []
        # Tokens an in-flight transfer reads: an admission's reclaim keeps them.
        self.reading = 0

    def reclaimable_tokens(self, admission=False):
        if self.pinned:
            return 0
        return len(self.held) - (self.reading if admission else 0)

    def unreclaimable_tokens(self):
        return len(self.held) if self.pinned else 0

    def reclaim(self, num_tokens, admission=False):
        self.admissions.append(admission)
        deliverable = max(0, len(self.held) - self.undeliverable)
        if admission:
            deliverable = max(0, deliverable - self.reading)
        freed = 0 if self.pinned else min(num_tokens, deliverable)
        if freed:
            keep = len(self.held) - freed
            self.allocator.free(self.held[keep:])
            self.held = self.held[:keep]
        self.reclaims.append(freed)
        return freed


class _Receiver:
    """Stands in for the KV transport: the prefill's write lands at step `done_at`,
    together with the room id and first token it writes into the metadata slot."""

    abort_notified = True
    init_time = None
    alloc_gen = 0
    kv_mgr = SimpleNamespace(enable_deferred_decode_kv_release=False)

    def __init__(self, node, room, done_at):
        self.node = node
        self.room = room
        self.done_at = done_at
        self.decode_req = None
        self.prefill_info = None
        self.landed = False

    def poll(self):
        if self.node.step_count < self.done_at:
            return KVPoll.Transferring
        if not self.landed:
            idx = self.decode_req.metadata_buffer_index
            self.node.metadata_buffers.bootstrap_room[idx, 0] = self.room
            self.node.metadata_buffers.output_ids[idx, 0] = TOKEN
            self.landed = True
        return KVPoll.Success

    def ensure_abort_notified(self, force_arm=False):
        pass

    def failure_exception(self):
        raise RuntimeError("stub transfer failed")

    def abort(self):
        pass

    def clear(self):
        pass


class _DecodeNode:
    """A single-rank PD decode scheduler: real queues, pools, batches and retraction."""

    def __init__(self, pool_size):
        self.pool_size = pool_size
        self.step_count = 0
        self.retractions = []
        self.next_room = 1000
        # rid -> output length at which the model emits EOS.
        self.stop_at = {}
        self.req_to_token_pool = DecodeReqToTokenPool(
            size=ROWS,
            max_context_len=pool_size,
            device="cpu",
            enable_memory_saver=False,
            pre_alloc_size=ROWS,
        )
        kv_pool = MHATokenToKVPool(
            size=pool_size,
            page_size=1,
            dtype=torch.float16,
            head_num=1,
            head_dim=4,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        self.allocator = TokenToKVPoolAllocator(
            pool_size,
            dtype=torch.float16,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        storage = kv_storage_of(
            self.req_to_token_pool,
            self.allocator,
            shape=StaticPoolShape(
                has_window=False, has_state=False, token_capacity=pool_size
            ),
        )
        self.tree_cache = UnifiedRadixCache(
            CacheInitParams(
                disable=True,
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.allocator,
                page_size=1,
                tree_slots=tuple(storage.tree_slots()),
            )
        )
        self.metadata_buffers = MetadataBuffers(
            size=4 * ROWS,
            hidden_size=2,
            hidden_states_dtype=torch.float32,
            max_sampling_mask_tokens=0,
        )
        self.scheduler = self._build_scheduler()
        meta_alloc = ReqToMetadataIdxAllocator(4 * ROWS)
        self.scheduler.disagg_decode_transfer_queue = self._build_transfer_queue(
            meta_alloc
        )
        self.scheduler.disagg_decode_prealloc_queue = self._build_prealloc_queue(
            meta_alloc
        )

    def _build_scheduler(self):
        s = SimpleNamespace(
            disaggregation_mode=DisaggregationMode.DECODE,
            enable_overlap=False,
            enable_hisparse=False,
            enable_lora=False,
            enable_decode_hicache=False,
            enable_priority_scheduling=False,
            enable_skip_finishing_decode=False,
            scheduler_stage_metrics=None,
            uocr_runtime=None,
            decode_offload_manager=None,
            hisparse_coordinator=None,
            kv_checksum_computer=None,
            forward_ct=0,
            last_batch=None,
            tree_cache=self.tree_cache,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.allocator,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            tp_worker=SimpleNamespace(is_hybrid_swa=False),
            max_running_requests=ROWS,
            max_req_len=self.pool_size - 1,
            model_config=SimpleNamespace(
                context_len=self.pool_size,
                vocab_size=16,
                is_encoder_decoder=False,
                is_multimodal=False,
                num_key_value_heads=1,
                hidden_size=2,
                hf_eos_token_id={EOS},
                think_end_ids=None,
                self_opened_think_start_ids=None,
            ),
            metrics_reporter=SimpleNamespace(
                num_retracted_reqs=0, enable_metrics=False
            ),
            grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
            new_token_ratio_tracker=NewTokenRatioTracker.from_config(),
            invariant_checker=MagicMock(),
            waiting_queue=IndexedReqList(ListKind.WAITING),
            running_reqs=KeyedReqList(ListKind.DECODING),
            output_streamer=SimpleNamespace(stream_output=lambda *a, **k: None),
            running_batch=ScheduleBatch(reqs=[], device="cpu"),
        )
        s.request_retirer = RequestRetirer(
            tree_cache=self.tree_cache,
            beam_coordinator=SimpleNamespace(retire_group=lambda req: None),
            hisparse_coordinator=None,
            uocr_runtime=None,
            send_abort_output=lambda abort_req, req: None,
        )
        s._set_or_validate_priority = lambda req: True
        s._reqs_finishing_inflight = lambda batch: Scheduler._reqs_finishing_inflight(
            s, batch
        )
        s._add_request_to_queue = lambda req, is_retracted=False: (
            Scheduler._add_request_to_queue(s, req, is_retracted=is_retracted)
        )
        s._preallocate_new_requests = lambda: (
            SchedulerDisaggregationDecodeMixin._preallocate_new_requests(s)
        )
        processor = SimpleNamespace(
            model_config=s.model_config, logprob_result_processor=None
        )
        processor._maybe_update_reasoning_tokens = lambda req, tok: (
            SchedulerBatchResultProcessor._maybe_update_reasoning_tokens(
                processor, req, tok
            )
        )
        processor.commit_handoff_token = lambda req, tok, **kw: (
            SchedulerBatchResultProcessor.commit_handoff_token(
                processor, req, tok, **kw
            )
        )
        s.batch_result_processor = processor
        return s

    def _build_transfer_queue(self, meta_alloc):
        tq = DecodeTransferQueue.__new__(DecodeTransferQueue)
        tq.queue = IndexedReqList(
            ListKind.PD_RECEIVING, abort=tq._abort_receiving, req_of=lambda x: x.req
        )
        tq.gloo_group = None
        tq.req_to_metadata_buffer_idx_allocator = meta_alloc
        tq.tp_rank = 0
        tq.metadata_buffers = self.metadata_buffers
        tq.scheduler = self.scheduler
        tq.enable_host_receive = False
        tq.tree_cache = self.tree_cache
        tq.spec_algorithm = SpeculativeAlgorithm.NONE
        tq._skipped_checksum_signatures = set()
        tq.enable_staging = False
        tq.staging_handler = None
        tq.enable_deferred_kv_release = True
        tq.deferred_kv_release_timeout = 30
        tq._deferred_releases = IndexedReqList(
            ListKind.PD_RELEASING, req_of=lambda x: x[0].req
        )
        return tq

    def _build_prealloc_queue(self, meta_alloc):
        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        pq.req_to_token_pool = self.req_to_token_pool
        pq.token_to_kv_pool_allocator = self.allocator
        pq.token_to_kv_pool = self.allocator.get_kvcache()
        pq.draft_token_to_kv_pool = None
        pq.draft_kv_ring = None
        pq.is_mla_backend = False
        pq.metadata_buffers = self.metadata_buffers
        pq.req_to_metadata_buffer_idx_allocator = meta_alloc
        pq.scheduler = self.scheduler
        pq.transfer_queue = self.scheduler.disagg_decode_transfer_queue
        pq.tree_cache = self.tree_cache
        pq.host_pool = None
        pq.host_reserved_tokens = 0
        pq.host_window_entries = []
        pq.gloo_group = None
        pq._num_published_destinations = 0
        pq._defer_publish = False
        pq._pending_publish = []
        pq._publish_stream = None
        pq.tp_rank = 0
        pq.gpu_id = 0
        pq.bootstrap_port = 8998
        pq.max_total_num_tokens = self.pool_size
        pq.pp_rank = 0
        pq.pp_size = 1
        pq.num_reserved_decode_tokens = get_disagg().num_reserved_decode_tokens
        pq.transfer_backend = TransferBackend.MOONCAKE
        pq.queue = IndexedReqList(
            ListKind.PD_PREALLOC, abort=pq._abort_prealloc, req_of=lambda x: x.req
        )
        pq.retracted_queue = IndexedReqList(
            ListKind.PD_RETRACTED, abort=pq._abort_retracted
        )
        pq._prefill_dp_rank_queries = {}
        pq.held_rebootstrap_reqs = IndexedReqList(
            ListKind.PD_HELD, abort=pq._abort_held
        )
        pq.enable_staging = False
        pq.kv_manager = SimpleNamespace(
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[]),
            _rebind_rooms=set(),
            _rebind_gens={},
        )
        pq.kv_checksum_signature = 0
        pq._host_staged_admission_stats = None
        # The bootstrap handshake and the send of the destination pages to prefill.
        pq._resolve_pending_reqs = lambda: None
        pq._update_handshake_waiters = lambda *a, **k: None

        def publish_destination(*, decode_req, **_):
            decode_req.metadata_buffer_index = meta_alloc.alloc()

        pq._publish_destination = publish_destination
        return pq

    def enable_output_reserve(self, extra=None):
        """SGLANG_DISAGG_DECODE_OUTPUT_RESERVE, as the queue builds it at startup."""
        pq = self.scheduler.disagg_decode_prealloc_queue
        if extra is None:
            with envs.SGLANG_DISAGG_DECODE_OUTPUT_RESERVE.override(True):
                pq.output_reserve = DecodeOutputReserve.from_env(
                    allocator=self.allocator,
                    initial=pq.num_reserved_decode_tokens,
                    capacity=pq.max_total_num_tokens,
                )
        else:
            pq.output_reserve = DecodeOutputReserve(
                initial=pq.num_reserved_decode_tokens,
                extra=extra,
                capacity=pq.max_total_num_tokens,
                page_size=1,
            )
        self.scheduler.request_retirer.output_reserve = pq.output_reserve
        return pq.output_reserve

    def enable_yield(self, hold_tokens=0):
        """SGLANG_ENABLE_DISAGG_DECODE_YIELD on the output reserve, with an at-rest
        hold of ``hold_tokens``."""
        pq = self.scheduler.disagg_decode_prealloc_queue
        hold = None
        with envs.SGLANG_DISAGG_DECODE_OUTPUT_RESERVE.override(True):
            with envs.SGLANG_ENABLE_DISAGG_DECODE_YIELD.override(True):
                pq.output_reserve = DecodeOutputReserve.from_env(
                    allocator=self.allocator,
                    initial=pq.num_reserved_decode_tokens,
                    capacity=pq.max_total_num_tokens,
                )
                if hold_tokens:
                    hold = _AtRestHold(self.allocator, hold_tokens)
                    assert self.allocator.attach_external_cache(hold)
        self.scheduler.request_retirer.output_reserve = pq.output_reserve
        return hold

    def late_bind_snapshot(self):
        """The load snapshot this rank publishes under late binding."""
        pq = self.scheduler.disagg_decode_prealloc_queue
        with envs.SGLANG_DISAGG_DECODE_OUTPUT_RESERVE.override(
            pq.output_reserve is not None
        ):
            stats = DecodeLateBindStats(
                get_prealloc_queue=lambda: pq,
                get_running_reqs=lambda: self.scheduler.running_batch.reqs,
                get_held_tokens=lambda: 0,
            )
        load = LoadSnapshot(
            dp_rank=0, disaggregation=DisaggregationMetrics(mode="decode")
        )
        stats.on_publish(load)
        return load

    def arrive(
        self,
        rid,
        prompt_len,
        max_new_tokens,
        done_at,
        *,
        ignore_eos=False,
        stop_at=None,
    ):
        self.next_room += 1
        req = _make_req(
            rid,
            prompt_len,
            max_new_tokens,
            room=self.next_room,
            ignore_eos=ignore_eos,
        )
        if stop_at is not None:
            self.stop_at[rid] = stop_at
        receiver = _Receiver(self, self.next_room, done_at)
        decode_req = DecodeRequest(req=req, kv_receiver=receiver)
        receiver.decode_req = decode_req
        decode_req.waiting_for_input = True
        self.scheduler.disagg_decode_prealloc_queue.queue.join([decode_req])
        return req

    def _admit_prebuilt(self):
        s = self.scheduler
        new_batch = SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch(
            s, s.running_batch
        )
        if new_batch is None:
            return
        new_batch.process_prebuilt(SimpleNamespace(stash=lambda *a, **k: None))
        for req in new_batch.reqs:
            req.update_finish_state()
            if req.finished():
                s.request_retirer.release(req, checkpoint=True)
        new_batch.filter_batch()
        if new_batch.is_empty():
            return
        if s.running_batch.is_empty():
            s.running_batch = new_batch
        else:
            s.running_batch.merge_batch(new_batch)

    def step(self):
        """One normal decode loop iteration; the forward emits one token per request."""
        s = self.scheduler
        SchedulerDisaggregationDecodeMixin.process_decode_queue(s)
        self._admit_prebuilt()
        batch = s.running_batch
        if not batch.is_empty():
            batch = Scheduler.update_running_batch(s, batch)
            if batch is not None:
                s.running_batch = batch
        retracted = self.retracted_rids()
        if retracted and (not self.retractions or self.retractions[-1][1] != retracted):
            self.retractions.append((self.step_count, retracted, self.transfer_rids()))
        if batch is not None and not batch.is_empty():
            for req in batch.reqs:
                stop = len(req.output_ids) + 1 == self.stop_at.get(req.rid)
                req.output_ids.append(EOS if stop else TOKEN)
                req.update_finish_state()
                if req.finished():
                    s.request_retirer.release(req, checkpoint=True)
            batch.filter_batch()
            s.last_batch = batch
        else:
            s.last_batch = None
        self.step_count += 1

    def transfer_rids(self):
        queue = self.scheduler.disagg_decode_transfer_queue.queue
        return [decode_req.req.rid for decode_req in queue.items()]

    def retracted_rids(self):
        queue = self.scheduler.disagg_decode_prealloc_queue.retracted_queue
        return [req.rid for req in queue]

    def prealloc_rids(self):
        queue = self.scheduler.disagg_decode_prealloc_queue.queue
        return [decode_req.req.rid for decode_req in queue.items()]

    def step_until_retracted(self, steps):
        for _ in range(steps):
            self.step()
            if self.retracted_rids():
                return self.retracted_rids()
        raise AssertionError(f"no retraction in {steps} steps")

    def run_to_end(self, reqs, steps=5000):
        for _ in range(steps):
            if all(req.finished() for req in reqs):
                return
            self.step()


class _DecodeNodeTestCase(CustomTestCase):
    def setUp(self):
        # The transfer queue sizes its poll collectives from the gloo group.
        world_size = patch("torch.distributed.get_world_size", return_value=1)
        world_size.start()
        self.addCleanup(world_size.stop)
        enter_override(
            self,
            get_context().override_server_args(
                disaggregation_mode="decode", disable_radix_cache=True, page_size=1
            ),
        )
        get_context().override(
            "test", disaggregation_decode_retraction_backup="cpu_tensor"
        )

    def _assert_conserved(self, node, reqs, hold=None):
        for req in reqs:
            self.assertTrue(req.finished(), req.rid)
            self.assertNotIsInstance(req.finished_reason, FINISH_ABORT, req.rid)
        held = 0 if hold is None else len(hold.held)
        self.assertEqual(node.allocator.available_size() + held, node.pool_size)


class TestDecodeRetractionTransferProgress(_DecodeNodeTestCase):
    def _run(self, *, pool_size, transfer_done_at, steps):
        node = _DecodeNode(pool_size)
        reqs = [
            node.arrive("short", 100, 1200, done_at=0),
            node.arrive("long", 8000, 1500, done_at=0),
        ]
        node.step()
        reqs += [
            node.arrive("x1", 3000, 1200, done_at=transfer_done_at),
            node.arrive("x2", 3200, 1200, done_at=transfer_done_at),
        ]
        retracted_at_arrival = None
        for _ in range(steps):
            node.step()
            if node.step_count == transfer_done_at + 1:
                retracted_at_arrival = node.retracted_rids()
            if all(req.finished() for req in reqs):
                break
        return node, reqs, retracted_at_arrival

    def _assert_all_finished(self, node, reqs):
        for req in reqs:
            self.assertIsInstance(req.finished_reason, FINISH_LENGTH, req.rid)
        self.assertEqual(node.allocator.available_size(), node.pool_size)

    def test_arrived_transfers_run_while_a_retracted_request_waits(self):
        """KV that arrives while a request sits in the retracted queue must still be
        admitted, or the retracted request and the transfers wait on each other."""
        node, reqs, retracted_at_arrival = self._run(
            pool_size=SMALL_POOL, transfer_done_at=1100, steps=4000
        )
        # The retraction happened while both transfers were still in flight.
        self.assertEqual(node.retractions[0][1:], (["long"], ["x1", "x2"]))
        self.assertEqual(retracted_at_arrival, ["long"])
        self.assertEqual(node.transfer_rids(), [])
        self.assertEqual(node.retracted_rids(), [])
        self._assert_all_finished(node, reqs)

    def test_retraction_without_pending_transfers_resumes(self):
        """Control: the same small pool, the transfers land before the pool fills."""
        node, reqs, _ = self._run(pool_size=SMALL_POOL, transfer_done_at=2, steps=4000)
        self.assertTrue(node.retractions)
        for _, _, transfers in node.retractions:
            self.assertEqual(transfers, [])
        self._assert_all_finished(node, reqs)

    def test_large_pool_never_retracts(self):
        """Control: a pool large enough for every request."""
        node, reqs, _ = self._run(
            pool_size=4 * SMALL_POOL, transfer_done_at=1100, steps=4000
        )
        self.assertEqual(node.retractions, [])
        self._assert_all_finished(node, reqs)


class TestDecodeOutputReserve(_DecodeNodeTestCase):
    """SGLANG_DISAGG_DECODE_OUTPUT_RESERVE: admission reserves each admitted
    request's remaining output instead of a fixed 512 tokens per request."""

    def _giant_and_two_transfers(self, node):
        """A decode rank's overflow, scaled down: a forced giant still generating,
        past the 4096-token clip of the native single-request guard, when two
        transfers arrive; 512 tokens each leave the giant's growth uncovered."""
        giant = node.arrive("giant", 4000, 6400, done_at=0, ignore_eos=True)
        for _ in range(5000):
            if len(giant.output_ids) >= 4200:
                break
            node.step()
        self.assertEqual(len(giant.output_ids), 4200)
        landing = node.step_count + 2
        reqs = [
            giant,
            node.arrive("t1", 3000, 1000, done_at=landing, ignore_eos=True),
            node.arrive("t2", 3000, 1000, done_at=landing, ignore_eos=True),
        ]
        node.step()
        return reqs

    def test_giant_still_generating_leaves_the_second_transfer_waiting(self):
        node = _DecodeNode(SMALL_POOL)
        reserve = node.enable_output_reserve()
        reqs = self._giant_and_two_transfers(node)
        # 16,384 - 8,200 held - 2,200 the giant still grows - t1's 4,000 leaves
        # less than t2's 4,000.
        self.assertEqual(node.prealloc_rids(), ["t2"])
        # The fixed reserve would have admitted it.
        self.assertEqual(reserve.deferred_reqs, 1)
        # Late binding sees the same need: t2 counts as committed.
        load = node.late_bind_snapshot()
        self.assertEqual(
            load.output_reserve.committed_tokens,
            SMALL_POOL - reserve.slack + 3000 + reserve.reserve_of(reqs[2]),
        )
        node.run_to_end(reqs)
        self.assertEqual(node.retractions, [])
        self.assertEqual(reserve.retracted_reqs, 0)
        self._assert_conserved(node, reqs)

    def test_without_reserve_giant_and_two_transfers_retract(self):
        """Control: the switch off admits both transfers, and the giant's growth
        retracts a running request."""
        node = _DecodeNode(SMALL_POOL)
        reqs = self._giant_and_two_transfers(node)
        self.assertEqual(node.prealloc_rids(), [])
        self.assertIsNone(node.late_bind_snapshot().output_reserve)
        node.run_to_end(reqs)
        self.assertTrue(node.retractions)
        self._assert_conserved(node, reqs)

    def test_reserve_is_clamped_per_request(self):
        reserve = DecodeOutputReserve(
            initial=512, extra=2, capacity=1 << 30, page_size=1
        )
        reqs = {
            "over": _make_req("over", 100, 1000),
            "under": _make_req("under", 100, 1000),
            "forced": _make_req("forced", 100, 3500, ignore_eos=True),
            "short": _make_req("short", 100, 70),
        }
        for rid, generated in (("over", 700), ("under", 100), ("forced", 1000)):
            reqs[rid].output_ids.extend([TOKEN] * generated)
        self.assertEqual(
            {rid: reserve.reserve_of(req) for rid, req in reqs.items()},
            {"over": 2, "under": 414, "forced": 2502, "short": 72},
        )
        running = [reqs["over"], reqs["under"], reqs["forced"]]
        reserve.scan_running(running)
        # Unclamped, the request past its estimate would lend 188 tokens to the others.
        self.assertEqual(reserve.total(), 2 + 414 + 2502)
        reserve.admit(reqs["short"])
        self.assertEqual(reserve.total(), 2 + 414 + 2502 + 72)
        reserve.scan_running(running + [reqs["short"]])
        self.assertEqual(reserve.total(), 2 + 414 + 2502 + 72)
        reserve.retract(reqs["short"])
        reserve.scan_running(running)
        self.assertEqual(reserve.total(), 2 + 414 + 2502)
        # A request ending between scans takes out what the last scan counted.
        alone = DecodeOutputReserve(initial=512, extra=2, capacity=1 << 30, page_size=1)
        late = _make_req("late", 100, 3500, ignore_eos=True)
        alone.admit(late)
        late.output_ids.extend([TOKEN] * 1000)
        alone.scan_running([late])
        self.assertEqual(alone.total(), 2502)
        alone.release(late)
        self.assertEqual(alone.total(), 0)
        # Pages plus reserve stay within capacity (page rounding taken off).
        small = DecodeOutputReserve(initial=512, extra=80, capacity=3000, page_size=64)
        self.assertEqual(small.reserve_of(reqs["forced"]), 3000 - 63 - 100 - 1000)

    def test_expected_output_follows_finished_requests(self):
        reserve = DecodeOutputReserve(
            initial=512, extra=2, capacity=1 << 30, page_size=1
        )
        fresh = _make_req("fresh", 100, 4000)
        self.assertEqual(reserve.reserve_of(fresh), 514)

        def finish(count, length, reason):
            for i in range(count):
                req = _make_req(f"f{i}", 10, 4000)
                req.output_ids.extend([TOKEN] * length)
                req.finished_reason = reason
                reserve.admit(req)
                reserve.release(req)

        finish(1, 100, FINISH_LENGTH(length=100))
        self.assertEqual(reserve.mean_output_tokens(), 100)
        self.assertEqual(reserve.reserve_of(fresh), 102)
        finish(DecodeOutputReserve.WINDOW, 300, FINISH_LENGTH(length=300))
        self.assertEqual(reserve.mean_output_tokens(), 300)
        finish(5, 4000, FINISH_ABORT())
        self.assertEqual(reserve.mean_output_tokens(), 300)
        finish(1, 301, FINISH_LENGTH(length=301))
        self.assertEqual(reserve.mean_output_tokens(), 301)
        self.assertEqual(reserve.reserve_of(_make_req("cap", 100, 70)), 72)
        self.assertEqual(reserve.total(), 0)

    def _replay_incident_admission(self, node):
        """Two forced requests run while two short ones arrive whose transfers
        take long; all four together outgrow the pool."""
        reqs = [
            node.arrive("r1", 6000, 3000, done_at=0, ignore_eos=True),
            node.arrive("r2", 1000, 3000, done_at=0, ignore_eos=True),
        ]
        for _ in range(200):
            node.step()
        reqs += [
            node.arrive("q1", 3000, 70, done_at=2600, ignore_eos=True),
            node.arrive("q2", 1500, 180, done_at=2600, ignore_eos=True),
        ]
        node.step()
        return reqs

    def test_output_reserve_admits_one_and_never_retracts(self):
        node = _DecodeNode(SMALL_POOL)
        reserve = node.enable_output_reserve()
        reqs = self._replay_incident_admission(node)
        self.assertEqual(node.prealloc_rids(), ["q2"])
        # The fixed 512 reserve would have admitted it.
        self.assertEqual(reserve.deferred_reqs, 1)
        load = node.late_bind_snapshot()
        q2 = reqs[3]
        self.assertEqual(
            load.output_reserve.committed_tokens,
            SMALL_POOL - reserve.slack + 1500 + reserve.reserve_of(q2),
        )
        node.run_to_end(reqs)
        self.assertEqual(node.retractions, [])
        self.assertEqual(reserve.retracted_reqs, 0)
        self._assert_conserved(node, reqs)

    def test_without_reserve_incident_admits_both_and_retracts(self):
        """Control: the fixed reserve admits both and a running request retracts."""
        node = _DecodeNode(SMALL_POOL)
        reqs = self._replay_incident_admission(node)
        self.assertEqual(node.prealloc_rids(), [])
        node.run_to_end(reqs)
        self.assertTrue(node.retractions)
        self._assert_conserved(node, reqs)

    def test_rebind_is_not_counted_as_a_retraction(self):
        node = _DecodeNode(SMALL_POOL)
        reserve = node.enable_output_reserve()
        pq = node.scheduler.disagg_decode_prealloc_queue
        req = node.arrive("r", 1000, 100, done_at=10**6)
        node.step()
        self.assertEqual(node.transfer_rids(), ["r"])
        pq.kv_manager._rebind_rooms.add(req.bootstrap_room)
        pq.kv_manager._rebind_gens[req.bootstrap_room] = 1
        pq.process_rebinds()
        self.assertEqual(node.prealloc_rids(), ["r"])
        self.assertEqual((reserve.rebinds, reserve.retracted_reqs), (1, 0))
        self.assertEqual(reserve.total(), 0)

    def test_request_filling_the_rank_is_admitted_alone(self):
        """input + max_new_tokens = max_req_len - 1: the lookahead alone would push
        its need past capacity, and it would wait at the head forever."""
        node = _DecodeNode(SMALL_POOL)
        node.enable_output_reserve(extra=80)
        reqs = [
            node.arrive("giant", 10000, SMALL_POOL - 10002, done_at=0, ignore_eos=True)
        ]
        node.step()
        self.assertEqual(node.prealloc_rids(), [])
        node.run_to_end(reqs, steps=SMALL_POOL)
        self._assert_conserved(node, reqs)

    def test_retraction_aborted_at_once_is_not_counted_as_a_retraction(self):
        node = _DecodeNode(SMALL_POOL)
        reserve = node.enable_output_reserve()
        req = node.arrive("r", 1000, 100, done_at=0)
        node.step()
        node.step()
        self.assertIn(req, node.scheduler.running_batch.reqs)
        retirer = node.scheduler.request_retirer
        retirer.retract(req, offload_kv=False)
        retirer.abort_retracted(req, reason=FINISH_ABORT())
        self.assertEqual((reserve.retracted_reqs, reserve.retract_aborts), (0, 1))


class TestDecodeYield(_DecodeNodeTestCase):
    """SGLANG_ENABLE_DISAGG_DECODE_YIELD: on the output reserve, an at-rest hold
    gives pages back before decode waits or retracts."""

    HOLD = 4000

    def _pair(self, node):
        # 13,000 final tokens: more than a SMALL_POOL keeps free beside the hold.
        return [
            node.arrive("a", 6000, 2000, done_at=0),
            node.arrive("b", 3000, 2000, done_at=0),
        ]

    def test_retracted_request_resumes_next_step_from_at_rest_cache(self):
        """The incident: a retracted request waited for minutes beside at-rest cache
        it could have used; it must resume within one step once the cache can yield."""
        node = _DecodeNode(SMALL_POOL)
        hold = node.enable_yield(self.HOLD)
        hold.pinned = True
        reqs = self._pair(node)
        node.step_until_retracted(2500)
        hold.pinned = False
        node.step()
        self.assertEqual(node.retracted_rids(), [])
        self.assertGreater(sum(hold.reclaims), 0)
        node.run_to_end(reqs)
        self.assertEqual(len(node.retractions), 1)
        reserve = node.scheduler.disagg_decode_prealloc_queue.output_reserve
        self.assertEqual(reserve.retracted_reqs, 1)
        # The hold gave only what decode lacked: 13,000 final tokens, 12,384 free.
        self.assertLess(self.HOLD - len(hold.held), 700)
        self._assert_conserved(node, reqs, hold)

    def test_without_yield_retracted_request_waits_beside_at_rest_cache(self):
        """Control: the same sequence with the hold invisible to SGLang."""
        node = _DecodeNode(SMALL_POOL)
        hold = _AtRestHold(node.allocator, self.HOLD)
        reqs = self._pair(node)
        node.step_until_retracted(2500)
        retracted_at = node.step_count
        while node.retracted_rids():
            node.step()
        # It resumed only when the other request finished and freed its KV.
        self.assertGreater(node.step_count - retracted_at, 100)
        node.run_to_end(reqs)
        self._assert_conserved(node, reqs, hold)

    def test_head_request_admitted_from_cache_instead_of_overtaken(self):
        node = _DecodeNode(SMALL_POOL)
        hold = node.enable_yield(8000)
        pq = node.scheduler.disagg_decode_prealloc_queue
        pq.prealloc_max_overtakes = 8
        reqs = [node.arrive("head", 9000, 100, done_at=5)]
        reqs += [node.arrive(f"s{i}", 100, 100, done_at=5) for i in range(8)]
        node.step()
        self.assertEqual(node.prealloc_rids(), [])
        self.assertEqual(pq._num_overtaking_admissions, 0)
        # The head took the hold's tail it lacked: 9,000 tokens against 8,384 free.
        self.assertEqual(hold.reclaims[0], 9000 - (SMALL_POOL - 8000))
        node.run_to_end(reqs)
        self.assertEqual(node.retractions, [])
        self._assert_conserved(node, reqs, hold)

    def test_without_yield_head_request_is_overtaken(self):
        """Control: the head does not fit in free pages and is passed over."""
        node = _DecodeNode(SMALL_POOL)
        _AtRestHold(node.allocator, 8000)
        pq = node.scheduler.disagg_decode_prealloc_queue
        pq.prealloc_max_overtakes = 8
        node.arrive("head", 9000, 100, done_at=5)
        for i in range(8):
            node.arrive(f"s{i}", 100, 100, done_at=5)
        node.step()
        self.assertEqual(node.prealloc_rids(), ["head"])
        self.assertGreater(pq._num_overtaking_admissions, 0)

    def test_decode_growth_takes_cache_pages_instead_of_retracting(self):
        node = _DecodeNode(SMALL_POOL)
        hold = node.enable_yield(self.HOLD)
        reqs = self._pair(node)
        node.run_to_end(reqs)
        self.assertEqual(node.retractions, [])
        self.assertLess(self.HOLD - len(hold.held), 700)
        self._assert_conserved(node, reqs, hold)

    def test_decode_growth_retracts_once_the_cache_is_spent(self):
        node = _DecodeNode(SMALL_POOL)
        hold = node.enable_yield(500)
        # 18,000 final tokens: more than the whole pool.
        reqs = [
            node.arrive("a", 9000, 2000, done_at=0),
            node.arrive("b", 5000, 2000, done_at=0),
        ]
        node.step_until_retracted(2500)
        self.assertEqual(len(hold.held), 0)
        node.run_to_end(reqs)
        self._assert_conserved(node, reqs, hold)

    def test_no_reclaim_while_free_pages_cover_demand(self):
        node = _DecodeNode(4 * SMALL_POOL)
        hold = node.enable_yield(self.HOLD)
        reqs = self._pair(node)
        node.run_to_end(reqs)
        self.assertEqual(hold.reclaims, [])
        reserve = node.scheduler.disagg_decode_prealloc_queue.output_reserve
        self.assertIsNotNone(reserve.slack)
        # The cache reclaims on its own and is never told the reserve's slack.
        self.assertFalse(hasattr(hold, "slack_tokens"))
        self._assert_conserved(node, reqs, hold)

    def test_early_stops_teach_the_estimate_and_cache_absorbs_errors(self):
        node = _DecodeNode(SMALL_POOL)
        hold = node.enable_yield(6000)
        outputs = [100, 1500, 300, 50, 900, 2000, 200, 700]
        reqs = []
        for wave in range(3):
            reqs += [
                node.arrive(
                    f"w{wave}r{i}", 1500, 4000, done_at=node.step_count, stop_at=out
                )
                for i, out in enumerate(outputs)
            ]
            node.run_to_end(reqs)
        self.assertEqual(node.retractions, [])
        self.assertGreater(sum(hold.reclaims), 0)
        reserve = node.scheduler.disagg_decode_prealloc_queue.output_reserve
        self.assertEqual(reserve.mean_output_tokens(), -(-sum(outputs) // len(outputs)))
        self._assert_conserved(node, reqs, hold)

    def test_short_reclaim_leaves_the_head_queued(self):
        """A cache that frees less than it counted must not fail the allocation:
        the request waits for the next pass."""
        node = _DecodeNode(SMALL_POOL)
        hold = node.enable_yield(8000)
        hold.undeliverable = 8000
        reqs = [node.arrive("head", 9000, 100, done_at=0)]
        node.step()
        self.assertEqual(node.prealloc_rids(), ["head"])
        reserve = node.scheduler.disagg_decode_prealloc_queue.output_reserve
        self.assertEqual(reserve.prealloc_short, 1)
        # An admission's reclaim says so: the cache may keep pages a transfer reads.
        self.assertEqual(hold.admissions, [True])
        hold.undeliverable = 0
        node.step()
        self.assertEqual(node.prealloc_rids(), [])
        node.run_to_end(reqs)
        self.assertEqual(node.retractions, [])
        self._assert_conserved(node, reqs, hold)

    def test_an_admission_budgets_only_what_an_admission_may_reclaim(self):
        """Pages an in-flight transfer reads are not in an admission's budget:
        the request waits without a short reclaim, and is admitted once the
        read ended."""
        node = _DecodeNode(SMALL_POOL)
        hold = node.enable_yield(8000)
        hold.reading = 8000
        reqs = [node.arrive("head", 9000, 100, done_at=0)]
        node.step()
        self.assertEqual(node.prealloc_rids(), ["head"])
        reserve = node.scheduler.disagg_decode_prealloc_queue.output_reserve
        self.assertEqual(reserve.prealloc_short, 0)
        self.assertEqual(hold.admissions, [])
        hold.reading = 0
        node.step()
        self.assertEqual(node.prealloc_rids(), [])
        node.run_to_end(reqs)
        self.assertEqual(node.retractions, [])
        self._assert_conserved(node, reqs, hold)

    def test_switch_off_attaches_nothing(self):
        node = _DecodeNode(SMALL_POOL)
        hold = _AtRestHold(node.allocator, self.HOLD)
        self.assertFalse(node.allocator.attach_external_cache(hold))
        self.assertIsNone(node.allocator.external_cache)

    def test_yield_requires_the_output_reserve(self):
        """Flag drift fails at startup instead of yielding to an unsized admission."""
        node = _DecodeNode(SMALL_POOL)
        pq = node.scheduler.disagg_decode_prealloc_queue
        with envs.SGLANG_ENABLE_DISAGG_DECODE_YIELD.override(True):
            with self.assertRaisesRegex(
                RuntimeError, "SGLANG_DISAGG_DECODE_OUTPUT_RESERVE=1"
            ):
                DecodeOutputReserve.from_env(
                    allocator=node.allocator,
                    initial=pq.num_reserved_decode_tokens,
                    capacity=pq.max_total_num_tokens,
                )


if __name__ == "__main__":
    unittest.main()
