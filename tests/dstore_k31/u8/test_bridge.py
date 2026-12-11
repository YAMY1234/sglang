"""CPU-only behavioral probes of the fixed SGLang bridge, without importing torch.

Extract exact method bodies from the selected checkout. These fixtures prove the
listed host contracts, not DMA completion, PP consensus, or an implemented retry.
"""

import ast
from copy import copy
from collections import deque
from enum import IntEnum
import logging
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest


SGLANG = Path(os.environ.get("SGLANG_BRIDGE_ROOT", Path(__file__).resolve().parents[3]))
SRT = SGLANG / "python/sglang/srt"


def method(path, cls, name, **namespace):
    tree = ast.parse((SRT / path).read_text())
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    node = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    mod = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(SRT / path), "exec"), namespace)
    return namespace[name]


PREFILL = "disaggregation/prefill.py"
PMIXIN = "SchedulerDisaggregationPrefillMixin"
COMMON = "disaggregation/common/conn.py"


class Poll(IntEnum):
    Success = 1
    Failed = 2
    Transferring = 3
    WaitingForInput = 4
    Bootstrapping = 5


def gate(orig, sched, req, *args, **kwargs):
    """Test adapter shape: exact outer AROUND gate, before any native effects."""
    if req.rid in sched.pending_verdicts:
        return None
    return orig(sched, req, *args, **kwargs)


class SendGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.early = staticmethod(method(PREFILL, PMIXIN, "_pp_pd_send_last_chunk_early", logger=logging.getLogger(__name__)))
        cls.public = staticmethod(method(PREFILL, PMIXIN, "send_kv_chunk"))
        cls.clear = staticmethod(method(PREFILL, PMIXIN, "clear_pending_chunk_send"))

    def fixture(self):
        calls = []
        req = NS(rid="read", disagg_kv_sender=NS(_early_send_wait_event=None))
        sched = NS(pending_verdicts={req.rid}, _send_kv_chunk=lambda *a, **k: calls.append((a, k)), disagg_prefill_early_sent_rids=set(), disagg_prefill_early_send_stats={"early": 0, "waited": 0})
        return sched, req, calls

    def test_outer_early_gate_suppresses_all_side_effects(self):
        sched, req, calls = self.fixture()
        gate(self.early, sched, req, object(), 17)
        self.assertEqual(calls, [])
        self.assertIsNone(req.disagg_kv_sender._early_send_wait_event)
        self.assertEqual(sched.disagg_prefill_early_sent_rids, set())
        self.assertEqual(sched.disagg_prefill_early_send_stats["early"], 0)

    def test_ready_early_gate_preserves_exact_native_call(self):
        sched, req, calls = self.fixture()
        sched.pending_verdicts.clear()
        event = object()
        gate(self.early, sched, req, event, 17)
        self.assertEqual(calls, [((req,), {"last_chunk": True, "first_output_id": 17, "send_aux": True})])
        self.assertIs(req.disagg_kv_sender._early_send_wait_event, event)
        self.assertEqual(sched.disagg_prefill_early_sent_rids, {req.rid})
        self.assertEqual(sched.disagg_prefill_early_send_stats["early"], 1)

    def test_gating_only_inner_send_leaves_early_effects(self):
        sched, req, calls = self.fixture()
        sched._send_kv_chunk = lambda *a, **k: None
        event = object()
        self.early(sched, req, event, None)
        self.assertIs(req.disagg_kv_sender._early_send_wait_event, event)
        self.assertEqual(sched.disagg_prefill_early_sent_rids, {req.rid})
        self.assertEqual(sched.disagg_prefill_early_send_stats["early"], 1)

    def test_public_gate_precedes_native_settle_wait(self):
        sched, req, calls = self.fixture()
        def must_not_wait(*a, **k):
            raise AssertionError("native blocking settle entered")
        sched._settle_early_sent_last_chunk = must_not_wait
        gate(self.public, sched, req, last_chunk=True)
        self.assertEqual(calls, [])

    def test_clear_pending_does_not_clear_queued_transfer(self):
        sched, req, calls = self.fixture()
        queued = NS(room=77, source_pages=[10, 11])
        sched.transfer_queue = deque([queued])
        sched.disagg_prefill_pending_chunk_rids = {req.rid}
        self.clear(sched, req)
        self.assertEqual(sched.disagg_prefill_pending_chunk_rids, set())
        self.assertIs(sched.transfer_queue[0], queued)


class RetryCursorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prepare = staticmethod(method(COMMON, "CommonKVSender", "_prepare_send_indices"))
        cls.send = staticmethod(method(COMMON, "CommonKVSender", "send", KVPoll=Poll))
        cls.reset = staticmethod(method("managers/schedule_batch.py", "Req", "reset_for_retract"))

    def test_nonterminal_cursor_reset_readdresses_same_suffix(self):
        sender = NS(curr_idx=9, num_kv_indices=20, kv_mgr=NS(kv_shard_size=1, enable_all_cp_ranks_for_transfer=False, is_dummy_cp_rank=False))
        sender.curr_idx = 0
        pages, index, is_last, skipped = self.prepare(sender, [100, 101])
        self.assertEqual((index.start, index.stop, sender.curr_idx), (0, 2, 2))
        self.assertFalse(is_last)
        self.assertFalse(skipped)

    def test_cursor_reset_does_not_reopen_terminal_sender(self):
        for terminal in (Poll.Success, Poll.Failed):
            with self.subTest(terminal=terminal):
                sender = NS(curr_idx=0, conclude_state=terminal)
                sender._prepare_send_indices = lambda *a: self.fail("terminal sender unexpectedly posted")
                self.send(sender, [10, 11])
                self.assertEqual(sender.curr_idx, 0)

    def test_native_dcp_worker_propagates_reset_cursor_and_native_prefix(self):
        """Real worker call + DCP entry method; descriptor-plan builder is observed."""
        path = "disaggregation/mooncake/conn.py"
        tree = ast.parse((SRT / path).read_text())
        manager_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MooncakeKVManager")
        worker = next(n for n in manager_class.body if isinstance(n, ast.FunctionDef) and n.name == "transfer_worker")
        call = next(n for n in ast.walk(worker) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "send_kvcache_dcp")
        expr = compile(ast.Expression(body=call), str(SRT / path), "eval")
        planned = []
        def plan(*args, **kwargs):
            planned.append(kwargs)
            return NS(empty=lambda: True)
        envs = NS(SGLANG_DISAGG_DCP_VECTORIZED_BLOCKS=NS(get=lambda: False), SGLANG_DISAGG_DCP_SEND_STATS_INTERVAL=NS(get=lambda: 0))
        send_dcp = method(path, "MooncakeKVManager", "send_kvcache_dcp", envs=envs,
            contiguous_runs=None, group_concurrent_contiguous=None,
            build_dcp_token_transfer_plan=plan)
        manager = NS(kv_args=NS(page_size=64, kv_layer_ids=[], kv_data_ptrs=[1000], num_draft_entries=0),
            get_mla_kv_ptrs_with_pp=lambda src, dst: (src, dst, None), dsa_index_k_dcp_entries=lambda info: None)
        manager.send_kvcache_dcp = lambda *a, **kw: send_dcp(manager, *a, **kw)
        info = NS(dst_kv_ptrs=[2000], dst_dcp_size=4, dst_dcp_rank=2,
            dst_kv_layer_ids=[], dst_kv_item_lens=None, dst_draft_rows_dcp_collapsed=False,
            dst_tp_rank=2, dst_attn_tp_size=4)
        sender = NS(curr_idx=4, num_kv_indices=20, kv_mgr=NS(kv_shard_size=1, enable_all_cp_ranks_for_transfer=False, is_dummy_cp_rank=False))
        for cursor in (4, 0):
            sender.curr_idx = cursor
            pages, index, _, _ = self.prepare(sender, [88])
            context = dict(self=manager, req=NS(mooncake_session_id="peer", decode_prefix_len=256),
                kv_chunk=NS(prefill_kv_indices=pages, index_slice=index, num_kv_tokens=64),
                target_rank_registration_info=info, chunked_dst_kv_indice=[50, 51],
                dcp_token_item_lens=[1], executor=None, pack_buffer=None, dcp_pack_cache={})
            self.assertEqual(eval(expr, context), 0)
        self.assertEqual([p["src_page_offset"] for p in planned], [4, 0])
        self.assertEqual([p["decode_prefix_len"] for p in planned], [256, 256])
        self.assertEqual([p["dcp_size"] for p in planned], [4, 4])
        self.assertEqual([p["physical_page_size"] for p in planned], [64, 64])
        self.assertEqual([p["num_kv_tokens"] for p in planned], [64, 64])

    def test_native_request_reset_keeps_early_and_sender_state(self):
        sender = NS(curr_idx=4, conclude_state=Poll.Success, _last_chunk_time=1.0, _inflight_since=2.0, _early_send_wait_event=object())
        req = NS(retraction_count=0, kv=NS(holds_kv=False), input_embeds=None, disagg_kv_sender=sender, disagg_settle_deferred=True, start_send_idx=512, disagg_decode_prefix_len=256)
        self.reset(req)
        self.assertTrue(req.disagg_settle_deferred)
        self.assertIs(req.disagg_kv_sender, sender)
        self.assertEqual((sender.curr_idx, sender.conclude_state, sender._last_chunk_time, sender._inflight_since), (4, Poll.Success, 1.0, 2.0))
        self.assertEqual((req.start_send_idx, req.disagg_decode_prefix_len), (512, 256))

    def test_queued_work_is_not_in_dequeued_outstanding_counter(self):
        """FastQueue is executed verbatim; the native counter lives in the worker."""
        source = ast.parse((SRT / "disaggregation/common/utils.py").read_text())
        klass = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "FastQueue")
        import threading
        ns = {"deque": deque, "threading": threading}
        exec(compile(ast.Module(body=[klass], type_ignores=[]), "FastQueue", "exec"), ns)
        queue = ns["FastQueue"]()
        env_names = ("SGLANG_DISAGG_TRANSFER_SHARD_BY_ROOM", "SGLANG_DISAGG_TRANSFER_SHARD_BY_DST_RR", "SGLANG_DISAGG_DCP_SEND_STATS_INTERVAL")
        envs = NS(**{name: NS(get=lambda: 0) for name in env_names})
        add = method("disaggregation/mooncake/conn.py", "MooncakeKVManager", "add_transfer_request",
            envs=envs, DisaggregationMode=NS(PREFILL="prefill"),
            KVPoll=Poll, TraceNullContext=lambda: None, TransferKVChunk=NS)
        manager = NS(disaggregation_mode="prefill", request_status={77: Poll.Transferring},
            check_status=lambda room: Poll.Transferring, transfer_infos={77: {"peer:9": object()}},
            transfer_queues=[queue], _xt_interval=0, _staging_outstanding={})
        add(manager, bootstrap_room=77, kv_indices=[10, 11], index_slice=slice(0, 2), is_last_chunk=False)
        self.assertEqual(manager._staging_outstanding.get(77, 0), 0)
        queued = queue.get()
        self.assertEqual(queued.room, 77)
        self.assertEqual(queued.prefill_kv_indices, [10, 11])


class HostIds(list):
    def tolist(self):
        return list(self)


class ResultBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.process = staticmethod(method(
            PREFILL, PMIXIN, "process_batch_result_disagg_prefill",
            is_aborted=lambda req: False,
            _send_before_checkpoint=lambda req, cache: False,
            get_disagg=lambda: NS(disaggregation_decode_allocation_policy="prefill_start"),
        ))

    def fixture(self):
        noop = lambda *a, **k: None
        def req(rid):
            return NS(rid=rid, inflight_middle_chunks=0, discard_output_reason=None,
                pending_bootstrap=False, return_sampling_mask=False,
                return_logprob=False, grammar=None, output_ids=[],
                time_stats=NS(set_prefill_finished_time=noop, set_prefill_transfer_queue_entry_time=noop))
        pending, healthy = req("pending"), req("healthy")
        batch = NS(reqs=[pending, healthy], spec_info=None, prefill_stats=None, dp_cooperation_info=None)
        result = NS(logits_output=None, next_token_ids=HostIds([17, 23]),
            extend_input_len_per_req=None, extend_logprob_start_len_per_req=None,
            copy_done=None, auxiliary_host_output=None, routed_experts_output=None,
            indexer_topk_output=None, next_draft_input=None, can_run_cuda_graph=False)
        sent, checkpoints, reports = [], [], []
        sched = NS(batch_result_processor=NS(snapshot_auxiliary_output_starts=lambda *a: {}, move_logprobs_to_cpu=noop),
            spec_algorithm=NS(is_eagle=lambda: False), tree_cache=object(),
            disagg_prefill_inflight_queue=[], checkpoint_disagg_prefill=lambda req: checkpoints.append(req.rid),
            send_kv_chunk=lambda req, **kw: sent.append(req.rid) if req.rid != "pending" else None,
            metrics_reporter=NS(report_prefill_stats=lambda **kw: reports.append(kw)),
            maybe_send_health_check_signal=noop)
        return sched, batch, result, sent, checkpoints, reports

    def test_sender_gate_alone_does_not_hold_pending_result(self):
        sched, batch, result, sent, checkpoints, reports = self.fixture()
        self.process(sched, batch, result)
        self.assertEqual(sent, ["healthy"])
        self.assertEqual(batch.reqs[0].output_ids, [17])
        self.assertEqual(checkpoints, ["pending", "healthy"])
        self.assertEqual(sched.disagg_prefill_inflight_queue, batch.reqs)

    def test_selective_host_views_can_hold_simple_payload_without_holding_peer(self):
        """Narrow proof only: no logprobs/spec/aux/finalizer/copy event or PP release."""
        sched, batch, result, sent, checkpoints, reports = self.fixture()
        batch_view, result_view = copy(batch), copy(result)
        batch_view.reqs = [batch.reqs[1]]
        result_view.next_token_ids = HostIds([result.next_token_ids[1]])
        self.process(sched, batch_view, result_view)
        self.assertEqual(batch.reqs[0].output_ids, [])
        self.assertEqual(batch.reqs[1].output_ids, [23])
        self.assertEqual(sent, ["healthy"])
        self.assertEqual(checkpoints, ["healthy"])
        self.assertEqual(sched.disagg_prefill_inflight_queue, [batch.reqs[1]])
        self.assertEqual(result.next_token_ids, [17, 23])

    def test_stage_local_selective_result_views_break_native_release_alignment(self):
        """Independent stage readiness changes the native ordered queue contract."""
        stage0, batch0, result0, *_ = self.fixture()
        self.process(stage0, batch0, result0)
        stage1, batch1, result1, *_ = self.fixture()
        batch_view, result_view = copy(batch1), copy(result1)
        batch_view.reqs = [batch1.reqs[1]]
        result_view.next_token_ids = HostIds([result1.next_token_ids[1]])
        self.process(stage1, batch_view, result_view)
        relayed = [req.rid for req in stage0.disagg_prefill_inflight_queue]
        polls = [Poll.Transferring] * len(relayed)
        release = method("managers/scheduler_pp_mixin.py", "SchedulerPPMixin", "_pp_pd_relay_prefill_release_polls",
            pp_sync_polls=lambda *a, **k: (relayed, polls),
            get_parallel=lambda: NS(pp_rank=1, pp_size=8),
            P2PTag=NS(DISAGG_RELEASE_PP_SYNC="release"), pp_sync_window=lambda: 1)
        stage1.pp_group = NS(is_first_rank=False)
        stage1.pp_release_sync_work_list = []
        stage1._pp_stage_release = False
        with self.assertRaisesRegex(AssertionError, "inflight queue differs"):
            release(stage1)

        # Only an alignment check: preserving the pending slot makes this native
        # boundary accept the queue, but says nothing about safe send/release.
        stage1.disagg_prefill_inflight_queue.insert(0, batch1.reqs[0])
        self.assertEqual(release(stage1), polls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
