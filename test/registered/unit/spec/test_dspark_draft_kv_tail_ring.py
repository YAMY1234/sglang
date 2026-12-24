import random
import threading
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import _resolve_dspark_draft_kv_tail_ring
from sglang.srt.disaggregation.base.conn import KVPoll, KVTransferMetric, StateType
from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
    KVTransferError,
    check_deferred_allocation_state_types,
)
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    DecodeRequest,
    DecodeTransferQueue,
)
from sglang.srt.disaggregation.utils import MetadataBuffers, draft_kv_ring_row_pairs
from sglang.srt.environ import envs
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinker,
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.platforms import current_platform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_draft_ring import (
    draft_kv_ring_paged_rows_per_req,
    draft_kv_ring_pool_rows,
)
from sglang.srt.speculative.dspark_components.dspark_draft_tail_ring import (
    DSparkDraftTailRing,
    DSparkDraftTailSender,
    DSparkDraftValidFromRing,
    draft_kv_tail_ring_unsupported_reason,
    draft_tail_floor,
)
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 128
WINDOW_LEFT = 4095
BLOCK = 8
REQ_ROWS = 6
MHA_DRAFT = {
    "num_hidden_layers": 5,
    "layer_types": ["sliding_attention"] * 5,
    "sliding_window": 4096,
}


def _pool():
    return SimpleNamespace(page_size=PAGE, maybe_get_custom_mem_pool=lambda: None)


def _ring(context_cap=0) -> DSparkDraftTailRing:
    return DSparkDraftTailRing(
        context_cap=context_cap,
        rows_per_req=draft_kv_ring_paged_rows_per_req(
            window_left=WINDOW_LEFT, block_size=BLOCK, page_size=PAGE
        ),
        dcp_size=1,
        req_to_token_rows=REQ_ROWS,
        device=torch.device("cpu"),
        window_left=WINDOW_LEFT,
        dcp_rank=0,
        pool=_pool(),
        page_size=PAGE,
    )


# A small ring for brute-force checks: a 24-position window, 4-row pages.
V_PAGE = 4
V_WINDOW_LEFT = 23
V_BLOCK = 3


def _small_ring(cls=DSparkDraftValidFromRing, **kwargs) -> DSparkDraftTailRing:
    return cls(
        **kwargs,
        rows_per_req=draft_kv_ring_paged_rows_per_req(
            window_left=V_WINDOW_LEFT, block_size=V_BLOCK, page_size=V_PAGE
        ),
        dcp_size=1,
        req_to_token_rows=REQ_ROWS,
        device=torch.device("cpu"),
        window_left=V_WINDOW_LEFT,
        dcp_rank=0,
        pool=SimpleNamespace(page_size=V_PAGE, maybe_get_custom_mem_pool=lambda: None),
        page_size=V_PAGE,
    )


def _reason(**overrides):
    kwargs = dict(
        draft_backend="trtllm_mha",
        disaggregation_mode="decode",
        disaggregation_enable_kv_checksum=False,
        disaggregation_transfer_backend="mooncake",
        disaggregation_decode_host_receive_threshold=1.0,
        enable_unified_memory=False,
        attn_cp_size=1,
        dcp_size=1,
        pp_size=1,
        draft_window_size=None,
        is_cuda=True,
    )
    kwargs.update(overrides)
    draft = kwargs.pop("draft", MHA_DRAFT)
    return draft_kv_tail_ring_unsupported_reason(
        lambda: SimpleNamespace(**draft, to_dict=lambda: draft), **kwargs
    )


def _hf_config(draft=MHA_DRAFT):
    return SimpleNamespace(**draft, to_dict=lambda: draft)


def _dspark_args(**overrides) -> ServerArgs:
    kwargs = dict(
        model_path="dummy",
        speculative_algorithm="DSPARK",
        speculative_draft_model_path="draft",
        speculative_num_draft_tokens=8,
        disaggregation_mode="decode",
        disaggregation_transfer_backend="mooncake",
    )
    kwargs.update(overrides)
    return ServerArgs(**kwargs)


def _resolve_tail_ring(args: ServerArgs, draft_hf_config) -> bool:
    """Runs the launch check with the switch on; the draft checkpoint's raw
    config is ``draft_hf_config``."""
    with (
        envs.SGLANG_DSPARK_DRAFT_KV_TAIL_RING.override(True),
        patch("sglang.srt.hf_transformers.get_config", return_value=draft_hf_config),
        patch.object(current_platform, "is_cuda", return_value=True),
    ):
        _resolve_dspark_draft_kv_tail_ring(args)
    return bool(resolution_result(args, "speculative_dflash_draft_kv_ring"))


class _Sender(CommonKVSender):
    def poll(self):
        raise NotImplementedError

    def failure_exception(self):
        raise NotImplementedError


def _status_mgr(tag=None, carries_reason=False) -> CommonKVManager:
    """The status-message half of a manager whose sender rank is 1."""
    mgr = CommonKVManager.__new__(CommonKVManager)
    mgr.kv_status_msg_tag = tag
    mgr.kv_status_msg_carries_reason = carries_reason
    mgr.attn_tp_rank, mgr.pp_size, mgr.pp_rank = 1, 1, 0
    mgr.attn_cp_size, mgr.attn_cp_rank = 1, 0
    return mgr


def _decode_mgr(tail_external=True) -> CommonKVManager:
    """A decode manager's room bookkeeping under prefill_complete."""
    mgr = CommonKVManager.__new__(CommonKVManager)
    mgr._status_lock = threading.Lock()
    mgr.request_status = {}
    mgr.defer_decode_allocation = True
    mgr.draft_tail_payloads = {} if tail_external else None
    mgr._deferred_ack_targets = {}
    mgr._deferred_ack_poisoned_rooms = set()
    mgr._staging_outstanding = {}
    mgr._staging_lock = threading.Lock()
    mgr.required_prefill_response_num_table = {}
    mgr.prefill_response_tracker = {}
    mgr.addr_to_rooms_tracker = defaultdict(set)
    mgr.failure_records = {}
    mgr.failure_lock = threading.Lock()
    return mgr


class _Read:
    """A draft-tail read handle the test finishes by hand."""

    def __init__(self, valid_from=None):
        self.finished = False
        self._valid_from = valid_from

    def done(self):
        return self.finished

    def valid_from(self):
        return self._valid_from


class _Poller:
    def __init__(self, status):
        self.status = status

    def poll(self):
        return self.status


def _transfer_queue(decode_reqs, tail_external=True) -> DecodeTransferQueue:
    tq = DecodeTransferQueue.__new__(DecodeTransferQueue)
    tq.queue = SimpleNamespace(items=lambda: decode_reqs)
    tq.scheduler = SimpleNamespace(enable_decode_hicache=False)
    tq.draft_tail_external = tail_external
    tq.draft_tail_reads = tq.draft_tail_reads_last = 0
    tq.draft_tail_read_wait_ms = 0.0
    return tq


def _decode_req(slot=2, room=77, receiver=None, read=None) -> DecodeRequest:
    req = SimpleNamespace(
        rid="r",
        bootstrap_room=room,
        bootstrap_host="10.0.0.1",
        kv=SimpleNamespace(req_pool_idx=slot),
    )
    return DecodeRequest(req=req, kv_receiver=receiver, draft_tail_read=read)


class TestDSparkDraftKVTailRing(CustomTestCase):
    def test_transfer_metric_counts_ring_rows_at_their_own_size(self):
        mgr = CommonKVManager.__new__(CommonKVManager)
        mgr.kv_item_lens_sum = 100
        mgr.state_item_lens_sum = 7  # the other states
        mgr.draft_ring_state_index = 1
        mgr.draft_ring_row_bytes = 1000
        mgr._kv_replica_factor = 1
        sender = _Sender.__new__(_Sender)
        sender._transfer_metric = KVTransferMetric()
        sender._transfer_num_kv_indices = 0
        sender._transfer_num_state_indices = 0
        sender.kv_mgr = mgr
        sender._record_transfer_indices(
            np.arange(10, dtype=np.int32),
            [np.arange(10, dtype=np.int32), np.arange(3, dtype=np.int32), None],
        )
        self.assertEqual(
            sender.get_transfer_metric().transfer_total_bytes,
            10 * 100 + 10 * 7 + 3 * 1000,
        )

    def test_floor(self):
        self.assertEqual(draft_tail_floor(100, WINDOW_LEFT, PAGE), 0)
        self.assertEqual(draft_tail_floor(4096 + 127, WINDOW_LEFT, PAGE), 0)
        self.assertEqual(draft_tail_floor(4096 + 128, WINDOW_LEFT, PAGE), 128)
        self.assertEqual(
            draft_tail_floor(150000, WINDOW_LEFT, PAGE), (150000 - 4096) // PAGE * PAGE
        )
        self.assertEqual(draft_tail_floor(150000, WINDOW_LEFT, PAGE, 512), 149376)
        self.assertEqual(draft_tail_floor(300, WINDOW_LEFT, PAGE, 512), 0)

    def test_decode_pages_hold_the_ring_locs_of_the_window(self):
        ring = _ring()
        for req, seq_len in ((0, 5), (2, 4096), (3, 4097), (5, 123457)):
            pages = ring.transfer_rows(req, seq_len)
            floor = draft_tail_floor(seq_len, WINDOW_LEFT, PAGE)
            self.assertEqual(int(ring.min_pos[req]), floor)
            self.assertEqual(pages.dtype, np.int32)
            self.assertEqual(len(pages), -(-(seq_len - floor) // PAGE))
            self.assertLessEqual(len(pages), ring.pages_per_req - 1)
            # Page j of the transfer is where the ring keeps positions
            # floor + j * PAGE ...: the rows the draft reads them from.
            positions = torch.arange(floor, seq_len)
            want = ring.locs(torch.full_like(positions, req), positions)
            got = (
                torch.from_numpy(pages).to(torch.int64)[(positions - floor) // PAGE]
                * PAGE
                + (positions - floor) % PAGE
            )
            self.assertTrue(torch.equal(got, want))
            # The rows a later draft block writes do not alias a key its window
            # still reads.
            block = torch.arange(seq_len, seq_len + BLOCK)
            block_rows = ring.locs(torch.full_like(block, req), block)
            read_from = max(floor, seq_len + BLOCK - (WINDOW_LEFT + 1))
            still_read = want[read_from - floor :]
            self.assertFalse(set(block_rows.tolist()) & set(still_read.tolist()))

    def test_window_rows_equal_locs_and_are_shared_within_a_step(self):
        ring = _ring()
        ring.transfer_rows(1, 5000)
        ring.transfer_rows(3, 123457)
        ring.reset_floor(4, 77)
        reqs = torch.tensor([3, 1, 4, 0])
        starts = torch.tensor([123457, 5000, 77, 9])
        for step in range(0, 9000, 1777):
            positions_2d = (starts + step)[:, None] + torch.arange(BLOCK)[None, :]
            rows = ring.window_rows(reqs, positions_2d)
            want = ring.locs(reqs.repeat_interleave(BLOCK), positions_2d.reshape(-1))
            self.assertTrue(torch.equal(rows.reshape(-1), want))
            self.assertIs(ring.window_rows(reqs, positions_2d), rows)
        # A padded batch: more request indices than window rows.
        positions_2d = starts[:2, None] + torch.arange(BLOCK)[None, :]
        self.assertEqual(ring.window_rows(reqs, positions_2d).shape, (2, BLOCK))

    def test_pages_fit_the_pool(self):
        ring = _ring()
        pool_rows = draft_kv_ring_pool_rows(
            req_to_token_rows=REQ_ROWS, rows_per_req=ring.rows_per_req, page_size=PAGE
        )
        pages = ring.transfer_rows(REQ_ROWS - 1, 99999)
        self.assertLessEqual((int(pages.max()) + 1) * PAGE, pool_rows)

    def test_prefill_pages_pair_with_decode_pages(self):
        req_to_token = torch.arange(PAGE, PAGE + 3 * 200064, dtype=torch.int32).view(
            3, -1
        )
        sender = DSparkDraftTailSender(pool=_pool(), window_left=WINDOW_LEFT)
        ring = _ring()
        for seq_len in (7, 4096, 150001):
            src = sender.target_rows(req_to_token, 1, seq_len).numpy()
            dst = ring.transfer_rows(4, seq_len)
            floor = draft_tail_floor(seq_len, WINDOW_LEFT, PAGE)
            want = (req_to_token[1, floor:seq_len:PAGE] // PAGE).numpy()
            self.assertTrue(np.array_equal(src, want))
            a, b = draft_kv_ring_row_pairs(src, dst)
            self.assertEqual(len(a), len(dst))
            self.assertEqual(len(b), len(dst))

    def test_context_cap(self):
        ring = _ring(context_cap=512)
        pages = ring.transfer_rows(1, 10000)
        self.assertEqual(int(ring.min_pos[1]), (10000 - 512) // PAGE * PAGE)
        self.assertEqual(len(pages), 5)

    def test_both_sides_register_one_item_per_page(self):
        pool = _pool()
        infos = ([10, 20], [1 << 20, 1 << 20], [PAGE * 512] * 2)
        pool.get_contiguous_buf_infos = lambda: infos
        sender = DSparkDraftTailSender(pool=pool, window_left=WINDOW_LEFT)
        self.assertEqual(sender.ring_buf_infos(), infos)
        self.assertEqual(sender.floor_buf_infos(), ([], [], []))
        self.assertTrue(sender.paged)
        ring = _ring()
        ring.pool = pool
        self.assertEqual(ring.ring_buf_infos(), infos)
        self.assertEqual(ring.floor_buf_infos(), ([], [], []))

    def test_unsupported_reasons(self):
        self.assertIsNone(_reason())
        self.assertIsNone(_reason(disaggregation_mode="prefill"))
        self.assertIn("PD", _reason(disaggregation_mode="null"))
        self.assertIn("nixl", _reason(disaggregation_transfer_backend="nixl"))
        self.assertIn("trtllm_mha", _reason(draft_backend="fa4"))
        self.assertIn("context- or pipeline-parallel", _reason(attn_cp_size=2))
        self.assertIn("context- or pipeline-parallel", _reason(dcp_size=2))
        self.assertIn("context- or pipeline-parallel", _reason(pp_size=2))
        self.assertIn("unified", _reason(enable_unified_memory=True))
        for mode in ("prefill", "decode"):
            self.assertIn(
                "kv-checksum",
                _reason(
                    disaggregation_mode=mode, disaggregation_enable_kv_checksum=True
                ),
            )
        self.assertIn(
            "sliding_attention",
            _reason(draft={**MHA_DRAFT, "layer_types": ["full_attention"] * 5}),
        )

    def test_launch_check_uses_the_backend_the_draft_worker_runs(self):
        # No draft override: the draft worker runs the target's backend.
        self.assertTrue(
            _resolve_tail_ring(
                _dspark_args(attention_backend="trtllm_mha"), _hf_config()
            )
        )
        self.assertTrue(
            _resolve_tail_ring(
                _dspark_args(
                    attention_backend="fa3",
                    speculative_draft_attention_backend="trtllm_mha",
                ),
                _hf_config(),
            )
        )
        with self.assertRaisesRegex(ValueError, "'fa3' is not trtllm_mha"):
            _resolve_tail_ring(_dspark_args(attention_backend="fa3"), _hf_config())

    def test_launch_check_accepts_attention_tp_with_dp(self):
        # Two attention-DP ranks of attention TP 4 (decode), and TP 4 (prefill).
        for mode, tp, dp, ring in (("decode", 8, 2, True), ("prefill", 4, 1, False)):
            args = _dspark_args(
                attention_backend="trtllm_mha",
                disaggregation_mode=mode,
                tp_size=tp,
                attn_dp_size=dp,
            )
            self.assertEqual(_resolve_tail_ring(args, _hf_config()), ring)

    def test_window_of_32768_positions(self):
        window_left = 32767
        rows = draft_kv_ring_paged_rows_per_req(
            window_left=window_left, block_size=BLOCK, page_size=PAGE
        )
        ring = DSparkDraftTailRing(
            rows_per_req=rows,
            dcp_size=1,
            req_to_token_rows=REQ_ROWS,
            device=torch.device("cpu"),
            window_left=window_left,
            dcp_rank=0,
            pool=_pool(),
            page_size=PAGE,
        )
        self.assertEqual(rows, 32768 + 2 * PAGE)
        for seq_len in (32768, 32769, 131071, 254001):
            pages = ring.transfer_rows(2, seq_len)
            floor = draft_tail_floor(seq_len, window_left, PAGE)
            self.assertLessEqual(floor, max(0, seq_len - 32768))
            self.assertEqual(len(pages), -(-(seq_len - floor) // PAGE))
            self.assertLess(len(pages), ring.pages_per_req)

    def test_launch_check_refuses_the_kv_checksum(self):
        with self.assertRaisesRegex(ValueError, "kv-checksum"):
            _resolve_tail_ring(
                _dspark_args(
                    attention_backend="trtllm_mha",
                    disaggregation_enable_kv_checksum=True,
                ),
                _hf_config(),
            )

    def test_ragged_commit_reuses_the_draft_blocks_ring_rows(self):
        ring = _ring()
        ring.transfer_rows(1, 5000)
        ring.transfer_rows(3, 123457)
        reqs = torch.tensor([3, 1])
        seq_lens = torch.tensor([123457, 5000])
        positions_2d = seq_lens[:, None] + torch.arange(BLOCK)[None, :]
        # The draft block of the step asks for the window first.
        draft_rows = ring.window_rows(reqs, positions_2d)

        injector = TargetHiddenKvInjector.__new__(TargetHiddenKvInjector)
        injector.draft_kv_ring = ring
        injector.verify_num_draft_tokens = BLOCK
        injector._block_pos_offsets = torch.arange(BLOCK)
        injector.draft_model_runner = SimpleNamespace(token_to_kv_pool=object())
        written = {}
        injector.inject_target_hidden = lambda **kw: written.update(kw)
        injector.inject_ragged(
            batch=SimpleNamespace(seq_lens=seq_lens, req_pool_indices=reqs),
            layout=None,
            hidden_strided=torch.zeros(2 * BLOCK, 4),
            commit_lens=torch.tensor([3, BLOCK]),
            bs=2,
            iteration_ids=None,
            verify_positions_2d=positions_2d,
        )
        # The commit reads the cached rows: same storage, no recompute.
        self.assertEqual(written["cache_loc"].data_ptr(), draft_rows.data_ptr())
        self.assertTrue(torch.equal(written["cache_loc"], draft_rows.reshape(-1)))
        self.assertTrue(torch.equal(written["positions"], positions_2d.reshape(-1)))
        self.assertIsNone(written["iteration_ids"])

    def test_deferred_allocation_accepts_the_ring_only_with_the_switch(self):
        # Paged SWA (a target with window layers) was accepted before the ring.
        states = [StateType.SWA, StateType.DRAFT_RING, StateType.REQUEST_ROW]
        with envs.SGLANG_DSPARK_DRAFT_KV_TAIL_RING.override(False):
            check_deferred_allocation_state_types([StateType.DSA, StateType.SWA])
            with self.assertRaises(ValueError):
                check_deferred_allocation_state_types(states)
        with envs.SGLANG_DSPARK_DRAFT_KV_TAIL_RING.override(True):
            check_deferred_allocation_state_types(states)
            with self.assertRaises(ValueError):
                check_deferred_allocation_state_types(states + [StateType.MAMBA])

    def _run_valid_from(self, ring, req, seq_len, valid_from, steps=100):
        """Brute-force model of one request: the transfer writes the sent pages
        (another request's rows before valid_from), then draft steps write their
        blocks; every key a step's queries read must be the request's own row of
        that position, and the last query sees exactly the expected window."""
        page, window = V_PAGE, V_WINDOW_LEFT + 1
        holds = {}  # ring row -> (owner, position)
        pages = ring.transfer_rows(req, seq_len)
        floor = draft_tail_floor(seq_len, V_WINDOW_LEFT, page)
        for p in range(floor, floor + len(pages) * page):
            row = int(pages[(p - floor) // page]) * page + (p - floor) % page
            holds[row] = ("own" if valid_from <= p < seq_len else "other", p)
        ring.set_valid_from(req, seq_len, valid_from)
        start = -(-valid_from // page) * page
        want_v = floor if start <= floor else seq_len if start > seq_len else start
        self.assertEqual(int(ring.min_pos[req]), want_v)

        reqs = torch.tensor([req])
        width = -(-(seq_len + (steps + 1) * V_BLOCK) // page) + 1
        page_cols = (torch.arange(width) % ring.pages_per_req).to(torch.int32)
        table = torch.empty((1, width), dtype=torch.int32)
        rng = random.Random(seq_len * 7 + valid_from)
        s = seq_len
        for _ in range(steps):
            positions_2d = s + torch.arange(V_BLOCK)[None, :]
            for p, row in zip(
                positions_2d[0].tolist(), ring.window_rows(reqs, positions_2d)[0]
            ):
                holds[int(row)] = ("own", p)
            kv_len = int(ring.relative_seq_lens(reqs, torch.tensor([s]))[0]) + V_BLOCK
            ring.fill_page_table(reqs, page_cols, table)
            v = int(ring.min_pos[req])
            # Keys of every query of the block, the first one's reaching furthest.
            for k in range(max(0, kv_len - V_BLOCK - V_WINDOW_LEFT), kv_len):
                row = int(table[0, k // page]) * page + k % page
                self.assertEqual(holds.get(row), ("own", v + k), (seq_len, s, k))
            last_query = [v + k for k in range(max(0, kv_len - window), kv_len)]
            self.assertEqual(
                last_query,
                list(range(max(want_v, s + V_BLOCK - window), s + V_BLOCK)),
            )
            s += rng.randint(1, V_BLOCK)
        self.assertGreater(s - seq_len, 3 * ring.rows_per_req)

    def test_valid_from_window_matches_a_brute_force_model(self):
        ring = _small_ring()
        cases = (
            (100, 0),  # floor 76: all sent rows are the request's own
            (100, 50),  # below the floor
            (100, 76),  # at the floor
            (100, 84),  # inside the window, on a page boundary
            (100, 85),  # off a boundary: up to 88
            (100, 97),  # rounds to the (aligned) prompt end: empty window
            (102, 99),  # rounds to 100: the last partial page only
            (102, 101),  # in the last partial page: empty window at 102
            (102, 102),  # the whole prompt restored
            (10, 8),  # a prompt shorter than the window
            (3, 2),  # shorter than a page
            (1001, 990),
        )
        # Slots are reused, so a request also starts from the previous one's shift.
        for i, (seq_len, valid_from) in enumerate(cases):
            self._run_valid_from(ring, i % REQ_ROWS, seq_len, valid_from)

    def test_valid_from_off_keeps_the_ring(self):
        plain, shifted = _small_ring(DSparkDraftTailRing), _small_ring()
        self.assertFalse(hasattr(plain, "_page_shift"))
        self.assertFalse(getattr(plain, "takes_valid_from", False))
        shifted.transfer_rows(1, 100)
        shifted.set_valid_from(1, 100, 85)
        for req, seq_len in ((0, 5), (1, 100), (3, 1001)):
            plain.transfer_rows(req, seq_len)
            shifted.transfer_rows(req, seq_len)
            shifted.set_valid_from(req, seq_len, 0)
        plain.reset_floor(4, 77)
        shifted.reset_floor(4, 77)
        self.assertTrue(torch.equal(plain.min_pos, shifted.min_pos))
        self.assertTrue(torch.equal(plain._floor_base, shifted._floor_base))
        reqs = torch.tensor([3, 1, 4, 0])
        cols = (torch.arange(40) % plain.pages_per_req).to(torch.int32)
        a = torch.empty((4, 40), dtype=torch.int32)
        b = torch.empty((4, 40), dtype=torch.int32)
        plain.fill_page_table(reqs, cols, a)
        shifted.fill_page_table(reqs, cols, b)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(
            torch.equal(a, cols[None, :] + (reqs * plain.pages_per_req + 1)[:, None])
        )

    def test_metadata_slot_round_trip(self):
        req = SimpleNamespace(
            metadata_buffer_index=1,
            output_ids=[7],
            cached_tokens=11,
            cached_tokens_device=5,
            cached_tokens_host=3,
            cached_tokens_storage=3,
            get_mm_token_counts=lambda: (1, 2, 4),
            return_logprob=False,
            return_sampling_mask=False,
            hidden_states_tensor=None,
            bootstrap_room=9,
            customized_info=None,
            draft_valid_from=4096,
        )
        for on in (True, False):
            with envs.SGLANG_DSPARK_DRAFT_VALID_FROM.override(on):
                bufs = MetadataBuffers(
                    size=2,
                    hidden_size=4,
                    hidden_states_dtype=torch.float32,
                    max_sampling_mask_tokens=0,
                )
            bufs.set_buf(req)
            cached = bufs.get_buf(1)[1]
            self.assertEqual(cached[:7].tolist(), [11, 5, 3, 3, 1, 2, 4])
            self.assertEqual(
                int(cached[MetadataBuffers.DRAFT_VALID_FROM_SLOT]), 4096 if on else 0
            )

    def test_valid_from_needs_the_ring(self):
        with (
            envs.SGLANG_DSPARK_DRAFT_VALID_FROM.override(True),
            envs.SGLANG_DSPARK_DRAFT_KV_TAIL_RING.override(False),
        ):
            with self.assertRaisesRegex(ValueError, "TAIL_RING=1"):
                _resolve_dspark_draft_kv_tail_ring(
                    _dspark_args(attention_backend="trtllm_mha")
                )

    def test_linker_load_sets_the_first_own_draft_position(self):
        self.assertFalse(UnifiedCacheLinker.restores_draft_kv)
        wrapper = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
        # Restores no draft KV: the request's own rows start after the load.
        wrapper.restores_draft_kv = False
        self.assertEqual(wrapper._draft_valid_from("r", 128, 640), 640)
        wrapper.restores_draft_kv = True
        wrapper.cache_linker = SimpleNamespace(
            draft_kv_valid_from=lambda rid, start, end: (
                UnifiedCacheLinker.draft_kv_valid_from(None, rid, start, end)
            )
        )
        self.assertEqual(wrapper._draft_valid_from("r", 128, 640), 0)
        # Restores only the last part of the load.
        wrapper.cache_linker = SimpleNamespace(
            draft_kv_valid_from=lambda rid, start, end: 512
        )
        self.assertEqual(wrapper._draft_valid_from("r", 128, 640), 512)

    def test_tail_external_needs_valid_from_and_prefill_complete(self):
        for valid_from, policy in ((False, "prefill_complete"), (True, "early")):
            with (
                envs.SGLANG_DSPARK_DRAFT_TAIL_EXTERNAL.override(True),
                envs.SGLANG_DSPARK_DRAFT_VALID_FROM.override(valid_from),
                envs.SGLANG_DSPARK_DRAFT_KV_TAIL_RING.override(True),
            ):
                with self.assertRaisesRegex(ValueError, "TAIL_EXTERNAL=1 needs"):
                    _resolve_dspark_draft_kv_tail_ring(
                        _dspark_args(
                            attention_backend="trtllm_mha",
                            disaggregation_decode_allocation_policy=policy,
                        )
                    )
        for mode in ("decode", "prefill"):
            with (
                envs.SGLANG_DSPARK_DRAFT_TAIL_EXTERNAL.override(True),
                envs.SGLANG_DSPARK_DRAFT_VALID_FROM.override(True),
            ):
                self.assertEqual(
                    _resolve_tail_ring(
                        _dspark_args(
                            attention_backend="trtllm_mha",
                            disaggregation_mode=mode,
                            disaggregation_decode_allocation_policy="prefill_complete",
                        ),
                        _hf_config(),
                    ),
                    mode == "decode",
                )

    def test_status_message_carries_the_payload_as_its_last_frame(self):
        W, F = KVPoll.WaitingForInput, KVPoll.Failed
        # Mooncake: three untagged frames, byte for byte as before without one.
        mgr = _status_mgr()
        plain = mgr._encode_kv_status_message(
            bootstrap_room=7, status=W, failure_reason=None
        )
        self.assertEqual(plain, [b"7", b"2", b"1"])
        self.assertEqual(mgr.parse_kv_status_message(plain), (7, W, 1, None, None))
        msg = mgr._encode_kv_status_message(
            bootstrap_room=7, status=W, failure_reason=None, draft_tail_payload=b"\0P"
        )
        self.assertEqual(msg, [b"7", b"2", b"1", b"", b"\0P"])
        self.assertEqual(mgr.parse_kv_status_message(msg), (7, W, 1, None, b"\0P"))
        # NIXL: a tag and a reason frame; a message without a payload is unchanged.
        mgr = _status_mgr(tag=b"KV_STATUS", carries_reason=True)
        failed = mgr._encode_kv_status_message(
            bootstrap_room=7, status=F, failure_reason="boom"
        )
        self.assertEqual(failed, [b"KV_STATUS", b"7", b"0", b"1", b"boom"])
        self.assertEqual(mgr.parse_kv_status_message(failed), (7, F, 1, "boom", None))
        msg = mgr._encode_kv_status_message(
            bootstrap_room=7, status=W, failure_reason=None, draft_tail_payload=b"P"
        )
        self.assertEqual(msg, [b"KV_STATUS", b"7", b"2", b"1", b"", b"P"])
        self.assertEqual(mgr.parse_kv_status_message(msg), (7, W, 1, None, b"P"))

    def test_readiness_carries_the_payload_before_and_after_registration(self):
        mgr = _status_mgr()
        rooms = mgr.deferred_bootstrap = DeferredBootstrap(timeout=60)
        sent = []
        mgr._send_multipart_locked = lambda addr, parts, is_ipv6: sent.append(
            (addr, parts)
        )

        def sender(room):
            s = _Sender.__new__(_Sender)
            s.kv_mgr, s.bootstrap_room, s._prefill_complete_time = mgr, room, None
            self.assertIsNotNone(rooms.open(room, s))
            return s

        a, b, c = ("10.0.0.1", 5001), ("10.0.0.2", 5002), ("10.0.0.3", 5003)
        # The endpoint registers before prefill completes.
        s1 = sender(1)
        mgr._notify_bootstrap(1, rooms.register(1, a))
        self.assertEqual(sent, [])
        s1.mark_prefill_complete(b"P1")
        self.assertEqual(
            sent, [("tcp://10.0.0.1:5001", [b"1", b"2", b"1", b"", b"P1"])]
        )
        # ... and after: the room kept the payload with its readiness.
        sent.clear()
        s2 = sender(2)
        s2.mark_prefill_complete(b"P2")
        self.assertEqual(sent, [])
        mgr._notify_bootstrap(2, rooms.register(2, b))
        self.assertEqual(
            sent, [("tcp://10.0.0.2:5002", [b"2", b"2", b"1", b"", b"P2"])]
        )
        # Without a payload: the readiness message as before.
        sent.clear()
        s3 = sender(3)
        mgr._notify_bootstrap(3, rooms.register(3, a))
        s3.mark_prefill_complete()
        self.assertEqual(sent, [("tcp://10.0.0.1:5001", [b"3", b"2", b"1"])])
        # Room 1's next request, registered while the first one concluded, does
        # not inherit the payload.
        sent.clear()
        self.assertTrue(rooms.conclude(1))
        self.assertIsNone(rooms.register(1, c))
        self.assertIsNone(rooms.close(1, s1, success=True))
        sender(1).mark_prefill_complete()
        self.assertEqual(sent, [("tcp://10.0.0.3:5003", [b"1", b"2", b"1"])])
        # A failed room sends Failed without it.
        sent.clear()
        s4 = sender(4)
        s4.mark_prefill_complete(b"P4")
        mgr._notify_bootstrap(4, rooms.fail(4))
        mgr._notify_bootstrap(4, rooms.register(4, a))
        self.assertEqual(
            sent,
            [("tcp://10.0.0.1:5001", [b"4", b"0", b"1"])],
        )

    def test_decode_keeps_the_payload_until_allocation_or_the_rooms_clear(self):
        W = KVPoll.WaitingForInput
        mgr = _decode_mgr()
        payloads = mgr.draft_tail_payloads
        seen_at_status = []
        update_status = mgr.update_status

        def spy(room, status):
            if status == W:
                seen_at_status.append(payloads.get(room))
            update_status(room, status)

        mgr.update_status = spy
        # Kept before the status admits the room.
        r1 = CommonKVReceiver(mgr, "p:1", 9)
        mgr.apply_prefill_status(
            bootstrap_room=9, status=W, prefill_rank=0, draft_tail_payload=b"P9"
        )
        self.assertEqual(seen_at_status, [b"P9"])
        self.assertEqual(mgr.request_status[9], W)
        # The room's clear drops it; a late readiness for the cleared room and
        # the room's next request never see it.
        r1.clear()
        self.assertNotIn(9, payloads)
        mgr.apply_prefill_status(
            bootstrap_room=9, status=W, prefill_rank=0, draft_tail_payload=b"old"
        )
        self.assertNotIn(9, payloads)
        CommonKVReceiver(mgr, "p:1", 9)
        self.assertNotIn(9, payloads)
        mgr.apply_prefill_status(bootstrap_room=9, status=W, prefill_rank=0)
        self.assertNotIn(9, payloads)
        # A room's new request also drops one left by a previous request.
        payloads[11] = b"stale"
        CommonKVReceiver(mgr, "p:1", 11)
        self.assertNotIn(11, payloads)
        # A prefill failure and an abort: the failure path's clear drops it.
        for room, fail in ((12, "prefill"), (13, "abort")):
            r = CommonKVReceiver(mgr, "p:1", room)
            mgr.apply_prefill_status(
                bootstrap_room=room, status=W, prefill_rank=0, draft_tail_payload=b"P"
            )
            if fail == "prefill":
                mgr.apply_prefill_status(
                    bootstrap_room=room,
                    status=KVPoll.Failed,
                    prefill_rank=0,
                    failure_reason="dead",
                )
            else:
                r.abort()
            self.assertEqual(r.poll(), KVPoll.Failed)
            with self.assertRaises(KVTransferError):
                r.failure_exception()
            self.assertNotIn(room, payloads)
        # Switch off: nothing kept.
        mgr = _decode_mgr(tail_external=False)
        CommonKVReceiver(mgr, "p:1", 9)
        mgr.apply_prefill_status(
            bootstrap_room=9, status=W, prefill_rank=0, draft_tail_payload=b"P9"
        )
        self.assertIsNone(mgr.draft_tail_payloads)
        self.assertEqual(mgr.request_status[9], W)

    def test_allocation_starts_one_read_with_the_rooms_payload(self):
        ring = _small_ring(DSparkDraftTailRing)
        handle = _Read()
        calls = []
        reader = SimpleNamespace(
            start=lambda req, payload, **kw: calls.append((req, payload, kw)) or handle
        )
        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        pq.draft_kv_ring = ring
        pq.kv_manager = SimpleNamespace(draft_tail_payloads={77: b"P", 78: b"Q"})
        pq.transfer_queue = _transfer_queue([])
        self.assertIsNone(pq.draft_tail_reader)
        pq.draft_tail_reader = reader
        dr = _decode_req(slot=2, room=77)
        rows = ring.transfer_rows(2, 100)
        pq._start_draft_tail_read(dr, rows, 100)
        # A page move's refresh builds the rows again: no second read.
        pq._start_draft_tail_read(dr, rows, 100)
        self.assertEqual(
            calls,
            [
                (
                    dr.req,
                    b"P",
                    dict(floor=76, first_page=1 + 2 * ring.pages_per_req, seq_len=100),
                )
            ],
        )
        self.assertEqual(int(rows[0]), ring.pages_of(2, 76, 77)[0])
        self.assertIs(dr.draft_tail_read, handle)
        self.assertEqual(pq.transfer_queue.draft_tail_reads, 1)
        # A fake transfer leaves the payload; a reader that declines is not counted.
        fake = _decode_req(slot=3, room=78)
        fake.req.bootstrap_host = "2.2.2.2"
        with patch(
            "sglang.srt.disaggregation.decode._is_fake_transfer", return_value=True
        ):
            pq._start_draft_tail_read(fake, ring.transfer_rows(3, 50), 50)
        self.assertEqual(pq.kv_manager.draft_tail_payloads, {78: b"Q"})
        pq.draft_tail_reader = SimpleNamespace(start=lambda req, payload, **kw: None)
        pq._start_draft_tail_read(_decode_req(slot=3, room=78), rows, 100)
        self.assertEqual(pq.kv_manager.draft_tail_payloads, {})
        self.assertEqual(pq.transfer_queue.draft_tail_reads, 1)

    def test_a_pending_read_holds_the_transfers_conclusion(self):
        S, F, T = KVPoll.Success, KVPoll.Failed, KVPoll.Transferring
        for final in (S, F):
            receiver = _Poller(T)
            read = _Read()
            dr = _decode_req(receiver=receiver, read=read)
            other = _decode_req(receiver=_Poller(S))
            tq = _transfer_queue([dr, other])
            polls = lambda: [p.poll() for p in tq._pollers()]
            self.assertIs(tq._pollers()[1], other.kv_receiver)
            self.assertEqual(polls(), [T, S])
            receiver.status = final
            clock = iter([100.0, 100.25])
            with patch("time.monotonic", lambda: next(clock)):
                self.assertEqual(polls(), [T, S])
                self.assertEqual(polls(), [T, S])
                read.finished = True
                self.assertEqual(polls(), [final, S])
            self.assertEqual(polls(), [final, S])
            # Only a Success that waited counts, once.
            self.assertEqual(tq.draft_tail_reads_last, int(final == S))
            self.assertEqual(tq.draft_tail_read_wait_ms, 250.0 if final == S else 0.0)
        # A read that ends first: the transfer concludes as it would without one.
        receiver = _Poller(T)
        read = _Read()
        tq = _transfer_queue([_decode_req(receiver=receiver, read=read)])
        read.finished = True
        self.assertEqual(tq._pollers()[0].poll(), T)
        receiver.status = S
        self.assertEqual(tq._pollers()[0].poll(), S)
        self.assertEqual(
            (tq.draft_tail_reads_last, tq.draft_tail_read_wait_ms), (0, 0.0)
        )
        # Switch off: the receivers themselves.
        dr = _decode_req(receiver=_Poller(S), read=_Read())
        tq = _transfer_queue([dr], tail_external=False)
        self.assertEqual(tq._pollers(), [dr.kv_receiver])

    def _commit_valid_from(self, read, meta_valid_from, seq_len=100, slot=2):
        """The ring's start after committing a transfer of ``seq_len`` tokens."""
        ring = _small_ring()
        ring.transfer_rows(slot, seq_len)
        cached = torch.zeros(16, dtype=torch.int64)
        cached[MetadataBuffers.DRAFT_VALID_FROM_SLOT] = meta_valid_from
        bufs = (torch.tensor([5]), cached) + (None,) * 11 + (torch.tensor([77]),)
        tq = DecodeTransferQueue.__new__(DecodeTransferQueue)
        tq.metadata_buffers = SimpleNamespace(
            get_buf=lambda idx: bufs, get_customized_info=lambda idx: None
        )
        tq.scheduler = MagicMock(kv_checksum_computer=None)
        tq.scheduler.disagg_decode_prealloc_queue.draft_kv_ring = ring
        tq.spec_algorithm = SimpleNamespace(is_none=lambda: True)
        dr = _decode_req(slot=slot, receiver=MagicMock(), read=read)
        dr.req.__dict__.update(
            origin_input_ids=[0] * seq_len,
            output_ids=[],
            return_logprob=False,
            return_sampling_mask=False,
            customized_info=None,
            time_stats=MagicMock(),
        )
        dr.metadata_buffer_index = 0
        tq._commit_transfer_to_req(dr)
        self.assertIsNone(dr.kv_receiver)
        return int(ring.min_pos[slot])

    def test_commit_starts_the_ring_at_the_earlier_valid_from(self):
        # Floor 76; prefill's own rows from 92.
        self.assertEqual(self._commit_valid_from(None, 92), 92)
        self.assertEqual(self._commit_valid_from(_Read(), 92), 92)
        self.assertEqual(self._commit_valid_from(_Read(80), 92), 80)
        self.assertEqual(self._commit_valid_from(_Read(81), 92), 84)
        self.assertEqual(self._commit_valid_from(_Read(40), 92), 76)
        self.assertEqual(self._commit_valid_from(_Read(96), 92), 92)
        self.assertEqual(self._commit_valid_from(_Read(0), 0), 76)

    def test_prefill_sends_no_page_before_valid_from(self):
        page, rows_per_page = V_PAGE, 64
        perm = torch.tensor(
            random.Random(3).sample(range(1, rows_per_page + 1), rows_per_page)
        )
        req_to_token = torch.zeros((3, rows_per_page * page), dtype=torch.int32)
        req_to_token[1] = (perm[:, None] * page + torch.arange(page)[None, :]).reshape(
            -1
        )
        ring = _small_ring(DSparkDraftTailRing)
        for seq_len, valid_from in (
            (100, 0),
            (100, 50),
            (100, 84),
            (100, 85),
            (100, 99),
            (102, 102),
            (7, 4),
        ):
            floor = draft_tail_floor(seq_len, V_WINDOW_LEFT, page)
            dst = ring.transfer_rows(4, seq_len)
            for skip in (True, False):
                sender = DSparkDraftTailSender(
                    pool=SimpleNamespace(page_size=page),
                    window_left=V_WINDOW_LEFT,
                    skip_before_valid_from=skip,
                )
                src = sender.target_rows(req_to_token, 1, seq_len, valid_from).numpy()
                a, b = draft_kv_ring_row_pairs(src, dst)
                sent = [
                    p
                    for p in range(floor, seq_len, page)
                    if not skip or p + page > valid_from
                ]
                self.assertEqual(a, [int(req_to_token[1, p]) // page for p in sent])
                self.assertEqual(
                    b,
                    [
                        int(ring.locs(torch.tensor([4]), torch.tensor([p]))[0]) // page
                        for p in sent
                    ],
                )

    def test_pages_of_and_rows_intact_match_a_brute_force_ring(self):
        ring = _small_ring(DSparkDraftTailRing, block_size=V_BLOCK)
        page, span = V_PAGE, ring.rows_per_req
        rng = random.Random(11)
        for slot, seq_len in ((1, 100), (2, 7), (3, 1001), (1, 30), (0, 64)):
            ring.transfer_rows(slot, seq_len)
            floor = draft_tail_floor(seq_len, V_WINDOW_LEFT, page)
            self.assertEqual(int(ring.floors[slot]), int(ring.min_pos[slot]))
            last = seq_len + 300 * V_BLOCK
            positions = torch.arange(max(0, floor - span), last + V_BLOCK)
            row_of = dict(
                zip(
                    positions.tolist(),
                    ring.window_rows(torch.tensor([slot]), positions[None, :])[
                        0
                    ].tolist(),
                )
            )
            holds = {}
            for p in range(floor, seq_len):
                holds[row_of[p]] = p
            s = seq_len
            while s < last - V_BLOCK:
                # The step in flight at length s writes its block.
                for p in range(s, s + V_BLOCK):
                    holds[row_of[p]] = p
                for start in range(max(0, floor - 2 * page), s):
                    self.assertEqual(
                        ring.rows_intact(slot, start, s),
                        holds.get(row_of[start]) == start,
                        (slot, seq_len, s, start),
                    )
                a = rng.randrange(floor, s)
                b = rng.randrange(a, s + V_BLOCK + 1)
                want = [
                    row_of[max(a, k * page)] // page
                    for k in range(a // page, -(-b // page))
                ]
                got = ring.pages_of(slot, a, b)
                self.assertEqual(got.dtype, np.int32)
                self.assertEqual(got.tolist(), want, (slot, a, b))
                s += rng.randint(1, V_BLOCK)
            self.assertGreater(s - seq_len, 10 * span)
        # A floor moved without a transfer is the one pages_of uses.
        shifted = _small_ring(block_size=V_BLOCK)
        shifted.transfer_rows(1, 102)
        shifted.set_valid_from(1, 102, 101)
        self.assertEqual(int(shifted.floors[1]), 102)
        self.assertEqual(
            shifted.pages_of(1, 102, 103).tolist(), [1 + shifted.pages_per_req]
        )
        shifted.reset_floor(1, 9)
        self.assertEqual(int(shifted.floors[1]), 9)


if __name__ == "__main__":
    unittest.main()
