"""CPU execution of the native prefill result loop and Atrium continuation.

No torch import: production AST bodies run with host payloads and observable
collaborators. This checks result ownership/alignment, not GPU/NIC completion.
"""

import ast
from collections import deque
from copy import copy
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace as NS
import unittest


SRT = Path(__file__).resolve().parents[3] / "python/sglang/srt"
Poll = NS(Bootstrapping=0, WaitingForInput=1, Transferring=2, Success=3, Failed=4)


class AbortReason:
    def __init__(self, message="aborted", status_code=500, **kwargs):
        self.message, self.status_code = message, status_code

    def to_json(self):
        return {"type": "abort", "message": self.message, "status_code": self.status_code}


class Request(NS):
    __hash__ = object.__hash__
    __eq__ = object.__eq__


def release_metadata(req, allocator):
    req.metadata_release_count += 1
    req.metadata_buffer_index = -1


def release_kv(req, *args, **kwargs):
    req.kv_release_count += 1
    req.kv.holds_kv = req.kv.holds_mamba = False


def prepare_abort(req, message, status_code):
    req.to_finish = AbortReason(message, status_code)


def compile_nodes(nodes, namespace, path):
    mod = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        *nodes,
    ], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), namespace)


def get_method(path, klass, name, namespace):
    tree = ast.parse((SRT / path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == klass)
    method = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == name)
    method.decorator_list = []
    # The exact continuation class is already extracted into this namespace.
    # Avoid its package import pulling torch/CUDA into this CPU-only fixture.
    if name == "defer_atrium_result":
        method.body = [n for n in method.body if not isinstance(n, ast.ImportFrom)]
    compile_nodes([method], namespace, SRT / path)
    return namespace[name]


def load_native():
    namespace = {
        "__name__": __name__, "dataclass": dataclass, "copy": copy,
        "deque": deque, "HTTPStatus": HTTPStatus,
        "is_aborted": lambda req: req.to_finish is not None or isinstance(req.finished_reason, AbortReason),
        "_send_before_checkpoint": lambda req, tree: False,
        "should_force_retry": lambda req: False,
        "get_disagg": lambda: NS(disaggregation_decode_allocation_policy="prefill_start"),
        "CacheRequestOutcome": NS(ABORT="abort", SUCCESS="success"),
        "maybe_release_metadata_buffer": release_metadata,
        "prepare_abort": prepare_abort,
        "release_kv_cache": release_kv,
        "park_chunked_prefill_enabled": lambda: False,
        "poll_and_all_reduce_attn_cp_tp_group": lambda senders, *groups: [sender.poll() for sender in senders],
        "KVPoll": Poll, "FINISH_ABORT": AbortReason,
        "FINISH_LENGTH": lambda length: NS(length=length),
        "_INFLIGHT_DIAG_REQUESTED": NS(is_set=lambda: False),
        "FAKE_BOOTSTRAP_HOST": "fake",
        "DisaggregationMode": NS(PREFILL="prefill"),
        "_make_abort_req": lambda req, finished_reason: NS(rid=req.rid, finished_reason=finished_reason),
    }
    path = SRT / "managers/auxiliary_output.py"
    tree = ast.parse(path.read_text())
    compile_nodes([next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CommittedTokens")], namespace, path)
    path = SRT / "disaggregation/prefill.py"
    tree = ast.parse(path.read_text())
    helpers = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in ("_atrium_read_identity", "_AtriumPrefillAttempt")]
    compile_nodes(helpers, namespace, path)
    path = SRT / "managers/scheduler_components/batch_result_processor.py"
    tree = ast.parse(path.read_text())
    helpers = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and "atrium" in n.name.lower()]
    processor = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SchedulerBatchResultProcessor")
    processor.decorator_list = []
    processor.body = [n for n in processor.body if isinstance(n, ast.FunctionDef) and n.name in (
        "_visible_output_len", "snapshot_auxiliary_output_starts", "_build_auxiliary_commits", "consume_auxiliary_output",
    )]
    compile_nodes([processor, *helpers], namespace, path)
    methods = {}
    for name in (
        "process_batch_result_disagg_prefill", "_complete_atrium_forward", "send_kv_chunk",
        "resume_atrium_results",
        "defer_atrium_result",
        "process_disagg_prefill_inflight_queue",
        "process_prefill_chunk", "check_bootstrap", "handle_pending_bootstrap", "handle_bootstrap_failure",
        "_retire_aborted_prefill_result", "clear_pending_chunk_send", "_apply_deferred_frees",
    ):
        methods[name] = get_method("disaggregation/prefill.py", "SchedulerDisaggregationPrefillMixin", name, namespace)
    scheduler_class = next(n for n in ast.parse((SRT / "disaggregation/prefill.py").read_text()).body if isinstance(n, ast.ClassDef) and n.name == "SchedulerDisaggregationPrefillMixin")
    for member in scheduler_class.body:
        if isinstance(member, ast.FunctionDef) and "atrium" in member.name and member.name not in methods:
            methods[member.name] = get_method("disaggregation/prefill.py", scheduler_class.name, member.name, namespace)
    methods["process_pending_chunked_abort"] = get_method("managers/scheduler.py", "Scheduler", "process_pending_chunked_abort", namespace)
    return namespace, type("NativeResultScheduler", (), methods)


class Tensor:
    def __init__(self, values, trace, name):
        self.values, self.trace, self.name = values, trace, name

    def tolist(self):
        self.trace.append(("tolist", self.name))
        return list(self.values)

    def to(self, device, non_blocking):
        self.trace.append(("to", self.name, device, non_blocking))
        return self

    def __getitem__(self, i):
        return NS(clone=lambda: (self.name, i, self.values[i]))


class Sender:
    def __init__(self, trace, rid):
        self.trace, self.rid = trace, rid
        self._atrium_send_blocked = False

    def resolve_atrium_read(self, identity, passed):
        self._atrium_send_blocked = not passed
        self.trace.append(("gate", self.rid, passed))
        return True


class NativeResultBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns, cls.Native = load_native()

    def fixture(self, count=2, statuses=None):
        trace = []
        sched = self.Native()
        reqs = []
        for i in range(count):
            rid = f"r{i}"
            stats = NS(**{
                name: (lambda label=name, rid=rid: trace.append((label, rid)))
                for name in ("set_prefill_finished_time", "set_prefill_transfer_queue_entry_time", "set_last_chunked_prefill_finish_time", "set_completion_time", "set_prefill_kv_transfer_finish_time")
            })
            stats.trace_ctx = NS(abort=lambda **kw: trace.append(("abort", kw)))
            req = Request(
                rid=rid, cache_request_handle=NS(attempt_id=4, rid=rid),
                inflight_middle_chunks=0, discard_output_reason=None, to_finish=None, finished_reason=None,
                pending_bootstrap=False, return_sampling_mask=False, return_logprob=False,
                grammar=None, output_ids=[], time_stats=stats, finished_len=None,
                finished=lambda: False, origin_input_ids=range(1024),
                extend_end=1024, tmp_end_idx=1024, metadata_buffer_index=i,
                metadata_release_count=0, kv_release_count=0,
                return_routed_experts=False, bootstrap_host="fake",
                disagg_kv_sender=Sender(trace, rid),
                kv=NS(holds_kv=False, holds_mamba=False),
            )
            if statuses is not None and statuses[i] is not None:
                read = (rid, 4)
                attempt = self.ns["_AtriumPrefillAttempt"](read)
                attempt.reads = [(read, statuses[i])]
                req._atrium_attempt = attempt
                req.disagg_kv_sender._atrium_send_blocked = statuses[i] != "PASS"
            reqs.append(req)
        batch = NS(reqs=reqs, spec_info=None, prefill_stats="stats", dp_cooperation_info=None, forward_iter=12)
        result = NS(
            logits_output=None, next_token_ids=Tensor([11 * (i + 1) for i in range(count)], trace, "tokens"),
            extend_input_len_per_req=None, extend_logprob_start_len_per_req=None,
            copy_done=NS(synchronize=lambda: trace.append(("copy_done",))),
            auxiliary_host_output=None, routed_experts_output=None, indexer_topk_output=None,
            next_draft_input=None, can_run_cuda_graph=False,
        )
        processor_type = self.ns["SchedulerBatchResultProcessor"]
        def snapshot(b, r):
            trace.append(("snapshot",))
            return processor_type.snapshot_auxiliary_output_starts(b, r)
        sched.batch_result_processor = NS(
            snapshot_auxiliary_output_starts=snapshot,
            move_logprobs_to_cpu=lambda **kw: trace.append(("logprobs_cpu",)),
            materialize_sampling_mask_output=lambda *args: trace.append(("masks_cpu",)),
            get_sampling_mask_finish_reason=lambda status: trace.append(("mask_status", status)) or None,
            add_sampling_mask_return_values=lambda i, req, logits: trace.append(("mask", i, req.rid)),
            consume_auxiliary_output=processor_type.consume_auxiliary_output,
            logprob_result_processor=NS(
                add_logprob_return_values=lambda i, req, pt, tokens, n, logits: trace.append(("logprob", i, req.rid, pt, n, tuple(tokens))),
                add_input_logprob_return_values=lambda i, req, logits, pt, n, **kw: trace.append(("input_logprob", i, req.rid, pt, n, kw)),
            ),
        )
        sched.spec_algorithm = NS(is_eagle=lambda: False)
        sched.tree_cache = NS(flush_pending_backups=lambda: None)
        sched.disagg_prefill_inflight_queue = []
        sched.checkpoint_disagg_prefill = lambda req, **kw: trace.append(("checkpoint", req.rid, kw))
        def send(req, **kw):
            self.assertFalse(req.disagg_kv_sender._atrium_send_blocked)
            trace.append(("send", req.rid, kw))
        sched.send_kv_chunk = send
        sched.metrics_reporter = NS(report_prefill_stats=lambda **kw: trace.append(("metrics",)))
        sched.maybe_send_health_check_signal = lambda: trace.append(("health",))
        sched.output_streamer = NS(stream_output=lambda *args: trace.append(("stream", args)))
        sched._retire_aborted_prefill_result = lambda req: trace.append(("retire", req.rid)) or True
        sched.optimistic_release_and_requeue = lambda req: trace.append(("requeue", req.rid))
        sched.chunked_req = None
        sched.enable_overlap = True
        sched._atrium_results = None
        sched._atrium_resuming = False
        sched._pp_pd_local_placeholder = False
        sched._pp_stage_release = False
        sched._pp_fence_reads = False
        sched._atrium_forwards = {}
        sched._atrium_failed_results = None
        sched._reads_quiet = True
        sched._atrium_read_quiet = lambda read: sched._reads_quiet
        sched._atrium_active_attempts = {
            id(req): req for req in reqs
            if getattr(req, "_atrium_attempt", None) is not None
            and req._atrium_attempt.status != "PASS"
        }
        return sched, batch, result, trace

    def attach(self, sched, batch, result):
        blocked = {r.rid: tuple(read for read, _ in r._atrium_attempt.reads) for r in batch.reqs if getattr(r, "_atrium_attempt", None) is not None and r._atrium_attempt.status != "PASS"}
        ctx = self.ns["AtriumPrefillResult"](batch, result, blocked)
        result._atrium_prefill_result = ctx
        return ctx

    @staticmethod
    def resolve(req, status):
        state = req._atrium_attempt
        state.reads = [(read, status) for read, _ in state.reads]

    @staticmethod
    def actions(trace, name):
        return [item for item in trace if item[0] == name]

    def native_retirement(self, sched, batch, trace):
        del sched._retire_aborted_prefill_result
        sched._settle_early_sent_last_chunk = lambda *args, **kw: False
        sched.disagg_prefill_pending_chunk_rids = set()
        sched.req_to_metadata_buffer_idx_allocator = object()
        sched.tree_cache.finish = lambda handle, outcome: trace.append(("cache_finish", handle.rid, outcome))
        for req in batch.reqs:
            req.disagg_kv_sender.abort = lambda req=req: trace.append(("sender_abort", req.rid))
            req.disagg_kv_sender.clear = lambda req=req: trace.append(("sender_clear", req.rid))
            req.update_finish_state = lambda req=req: setattr(req, "finished_reason", req.to_finish)

    def nonempty_streams(self, trace):
        return [[req.rid for req in event[1][0]] for event in self.actions(trace, "stream") if event[1][0]]

    def test_hold_peer_progress_and_ragged_original_offsets(self):
        sched, batch, result, trace = self.fixture(3, ["PENDING", None, None])
        batch.reqs[0].return_logprob = batch.reqs[2].return_logprob = True
        result.extend_input_len_per_req = [5, 3, 7]
        result.extend_logprob_start_len_per_req = [1, 2, 3]
        ctx = self.attach(sched, batch, result)
        sched.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual([r.output_ids for r in batch.reqs], [[], [22], [33]])
        self.assertEqual(self.actions(trace, "logprob"), [("logprob", 2, "r2", 4, 4, (11, 22, 33))])
        self.assertEqual(sched.disagg_prefill_inflight_queue, batch.reqs)
        self.resolve(batch.reqs[0], "PASS")
        sched.process_batch_result_disagg_prefill(ctx.batch, result)
        self.assertEqual([r.output_ids for r in batch.reqs], [[11], [22], [33]])
        self.assertEqual(self.actions(trace, "logprob")[-1], ("logprob", 0, "r0", 0, 4, (11, 22, 33)))
        self.assertEqual([x[1] for x in self.actions(trace, "send")], ["r1", "r2", "r0"])
        self.assertEqual(sched.disagg_prefill_inflight_queue, batch.reqs)
        self.assertTrue(ctx.complete)
        self.assertEqual(batch.reqs[0]._atrium_attempt.held_rows, 0)
        self.assertNotIn(id(batch.reqs[0]), sched._atrium_active_attempts)

    def test_miss_never_commits_but_preserves_ordered_final_slot(self):
        for initial in ("MISS", "PENDING"):
            with self.subTest(initial=initial):
                sched, batch, result, trace = self.fixture(statuses=[initial, None])
                ctx = self.attach(sched, batch, result)
                sched.process_batch_result_disagg_prefill(batch, result)
                if initial == "PENDING":
                    self.resolve(batch.reqs[0], "MISS")
                    sched.process_batch_result_disagg_prefill(ctx.batch, result)
                self.assertEqual([r.output_ids for r in batch.reqs], [[], [22]])
                self.assertEqual([x[1] for x in self.actions(trace, "send")], ["r1"])
                self.assertEqual([x[1] for x in self.actions(trace, "checkpoint")], ["r1"])
                self.assertEqual(self.actions(trace, "stream"), [])
                self.assertEqual(sched.disagg_prefill_inflight_queue, batch.reqs)
                self.assertTrue(ctx.complete)
                self.assertEqual(batch.reqs[0]._atrium_attempt.held_rows, 0)

    def test_middle_phase_and_end_are_snapshotted_and_counted_once(self):
        sched, batch, result, trace = self.fixture(statuses=["PENDING", None])
        req = batch.reqs[0]
        req.inflight_middle_chunks, req.extend_end, req.tmp_end_idx = 1, 512, 512
        sched.chunked_req = req
        ctx = self.attach(sched, batch, result)
        sched.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(req.inflight_middle_chunks, 0)
        req.tmp_end_idx, req.extend_end = 768, 768
        sched.chunked_req = None
        self.resolve(req, "PASS")
        sched.process_batch_result_disagg_prefill(ctx.batch, result)
        sched.process_batch_result_disagg_prefill(ctx.batch, result)
        self.assertEqual(req.inflight_middle_chunks, 0)
        self.assertEqual(req.output_ids, [])
        self.assertEqual(self.actions(trace, "send")[-1], ("send", "r0", {"last_chunk": False, "end_idx": 512}))
        self.assertEqual([r.rid for r in sched.disagg_prefill_inflight_queue], ["r1"])

    def test_middle_still_chunking_snapshot_prevents_late_optimistic_requeue(self):
        sched, batch, result, trace = self.fixture(statuses=["PENDING", None])
        req = batch.reqs[0]
        req.inflight_middle_chunks, req.extend_end, req.tmp_end_idx = 1, 512, 512
        req.pending_bootstrap = True
        sched.chunked_req = req
        ctx = self.attach(sched, batch, result)
        sched.process_batch_result_disagg_prefill(batch, result)
        sched.chunked_req = None
        self.resolve(req, "PASS")
        sched.process_batch_result_disagg_prefill(ctx.batch, result)
        self.assertEqual(self.actions(trace, "requeue"), [])
        self.assertEqual(req.output_ids, [])
        self.assertEqual(req.inflight_middle_chunks, 0)

    def test_optional_eagle_masks_grammar_and_finalizers_keep_original_rows(self):
        sched, batch, result, trace = self.fixture(statuses=["PENDING", None])
        sched.spec_algorithm = NS(is_eagle=lambda: True)
        draft = NS(
            hidden_states=Tensor([100, 200], trace, "hidden"),
            dsa_topk_indices=Tensor([300, 400], trace, "dsa"),
            topk_p=[0.1, 0.2], topk_index=[5, 6],
        )
        batch.spec_info = result.next_draft_input = draft
        result.routed_experts_output = NS(finalize=lambda: trace.append(("finalize", "routed")))
        result.indexer_topk_output = NS(finalize=lambda: trace.append(("finalize", "indexer")))
        result.logits_output = NS(sampling_mask_output=object(), next_token_sampling_mask_status=[7, 8])
        for req in batch.reqs:
            req.return_sampling_mask = True
            req.grammar = NS(accept_token=lambda token, rid=req.rid: trace.append(("grammar", rid, token)), finished=False)
        ctx = self.attach(sched, batch, result)
        sched.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(self.actions(trace, "grammar"), [("grammar", "r1", 22)])
        self.assertEqual(batch.reqs[1].hidden_states_tensor, ("hidden", 1, 200))
        self.assertEqual(batch.reqs[1].output_dsa_topk_indices, ("dsa", 1, 400))
        # EagleDraftInput.filter_batch rebinds these fields during recomposition.
        # A continuation must retain the original result coordinates/payloads.
        draft.topk_p, draft.topk_index = [9.9], [99]
        self.resolve(batch.reqs[0], "PASS")
        sched.process_batch_result_disagg_prefill(ctx.batch, result)
        self.assertEqual(batch.reqs[0].hidden_states_tensor, ("hidden", 0, 100))
        self.assertEqual(batch.reqs[0].output_dsa_topk_indices, ("dsa", 0, 300))
        self.assertEqual((batch.reqs[0].output_topk_p, batch.reqs[0].output_topk_index), (0.1, 5))
        self.assertEqual(self.actions(trace, "mask"), [("mask", 1, "r1"), ("mask", 0, "r0")])
        self.assertEqual(self.actions(trace, "mask_status"), [("mask_status", 8), ("mask_status", 7)])
        for event in ("copy_done", "snapshot", "tolist", "logprobs_cpu", "masks_cpu", "metrics", "health"):
            self.assertEqual(len(self.actions(trace, event)), 1, event)
        self.assertEqual(self.actions(trace, "finalize"), [("finalize", "routed"), ("finalize", "indexer")])
        self.assertEqual(self.actions(trace, "to"), [("to", "hidden", "cpu", False), ("to", "dsa", "cpu", False)])

    def test_native_copy_completion_retires_forward_even_while_payload_held(self):
        sched, batch, result, trace = self.fixture(statuses=["PENDING", None])
        state = batch.reqs[0]._atrium_attempt
        state.pending_forwards = 1
        sched._atrium_forwards = {batch.forward_iter: [(batch.reqs[0], state)]}
        ctx = self.attach(sched, batch, result)
        sched.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(state.pending_forwards, 0)
        self.assertEqual(state.held_rows, 1)
        self.assertEqual(ctx.rows[0].state, "HOLD")
        self.assertEqual(len(self.actions(trace, "copy_done")), 1)

    def test_native_result_installs_missing_hold_continuation_and_resumes(self):
        sched, batch, result, trace = self.fixture(statuses=["PENDING", None])
        req = batch.reqs[0]
        req._atrium_attempt.pending_forwards = 1
        sched._atrium_forwards = {batch.forward_iter: [(req, req._atrium_attempt)]}
        sched.process_batch_result_disagg_prefill(batch, result)
        ctx = result._atrium_prefill_result
        self.assertEqual(req.output_ids, [])
        self.assertEqual(batch.reqs[1].output_ids, [22])
        self.assertEqual(req._atrium_attempt.pending_forwards, 0)
        self.assertEqual(sched._atrium_results, [ctx])
        self.resolve(req, "PASS")
        sched.resume_atrium_results()
        sched.resume_atrium_results()
        self.assertEqual(req.output_ids, [11])
        self.assertEqual(sched._atrium_results, [])
        self.assertNotIn(id(req), sched._atrium_active_attempts)
        self.assertEqual([x[1] for x in self.actions(trace, "send")], ["r1", "r0"])

    def test_replay_preserves_earlier_pp_stage_placeholder_aux_policy(self):
        sched, batch, result, trace = self.fixture(statuses=["PENDING", None])
        del sched.send_kv_chunk  # Exercise the real native public sender wrapper.
        sched._pp_pd_local_placeholder = True
        sched._settle_early_sent_last_chunk = lambda *args, **kw: False
        sched.kv_checksum_computer = None
        sched._send_kv_chunk = lambda req, **kw: trace.append(("native_send", req.rid, kw))
        ctx = self.attach(sched, batch, result)
        sched.process_batch_result_disagg_prefill(batch, result)
        # The PP event loop resets this immediately after the original result.
        sched._pp_pd_local_placeholder = False
        self.resolve(batch.reqs[0], "PASS")
        sched._atrium_results = [ctx]
        sched.resume_atrium_results()
        self.assertEqual(self.actions(trace, "native_send"), [
            ("native_send", "r1", {"last_chunk": True, "end_idx": None, "send_aux": False}),
            ("native_send", "r0", {"last_chunk": True, "end_idx": None, "send_aux": False}),
        ])
        self.assertFalse(sched._pp_pd_local_placeholder)

    def test_pass_mask_abort_retires_held_inflight_placeholder_once(self):
        sched, batch, result, trace = self.fixture(statuses=["PENDING", None])
        req = batch.reqs[0]
        req.return_sampling_mask = True
        reason = AbortReason("mask rejected")
        result.logits_output = NS(sampling_mask_output=object(), next_token_sampling_mask_status=["bad", None])
        sched.batch_result_processor.get_sampling_mask_finish_reason = lambda status: reason if status == "bad" else None
        self.native_retirement(sched, batch, trace)
        ctx = self.attach(sched, batch, result)
        sched.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(sched.disagg_prefill_inflight_queue, batch.reqs)
        self.resolve(req, "PASS")
        sched.process_batch_result_disagg_prefill(ctx.batch, result)
        sched.process_batch_result_disagg_prefill(ctx.batch, result)
        self.assertEqual(sched.disagg_prefill_inflight_queue, batch.reqs)
        self.assertTrue(req._atrium_result_retired)
        self.assertEqual(req.output_ids, [])
        self.assertEqual(req.metadata_buffer_index, -1)
        self.assertEqual(req.metadata_release_count, 1)
        self.assertEqual(len(self.actions(trace, "sender_abort")), 1)
        self.assertEqual(len(self.actions(trace, "cache_finish")), 1)
        self.assertEqual(self.nonempty_streams(trace), [["r0"]])
        sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[Poll.Transferring, Poll.Transferring])
        self.assertEqual(sched.disagg_prefill_inflight_queue, batch.reqs)
        # The authoritative terminal poll removes only the ordered tombstone.
        sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[Poll.Failed, Poll.Transferring])
        self.assertEqual([r.rid for r in sched.disagg_prefill_inflight_queue], ["r1"])
        self.assertFalse(req._atrium_inflight_slot)
        self.assertEqual(req.metadata_release_count, 1)
        self.assertEqual(len(self.actions(trace, "sender_abort")), 1)
        self.assertEqual(len(self.actions(trace, "cache_finish")), 1)
        self.assertEqual(self.nonempty_streams(trace), [["r0"]])

    def test_local_pass_abort_reserves_same_slot_as_pending_peer_stage(self):
        stages = []
        for status in ("PASS", "PENDING"):
            sched, batch, result, trace = self.fixture(statuses=[status, None])
            req = batch.reqs[0]
            req.to_finish = AbortReason("client cancelled")
            self.native_retirement(sched, batch, trace)
            if status == "PENDING":
                self.attach(sched, batch, result)
            sched.process_batch_result_disagg_prefill(batch, result)
            stages.append((sched, batch, trace))
            self.assertEqual([r.rid for r in sched.disagg_prefill_inflight_queue], ["r0", "r1"])
            self.assertEqual(req.metadata_release_count, int(status == "PASS"))
        self.assertTrue(stages[0][1].reqs[0]._atrium_result_retired)
        self.assertEqual(self.nonempty_streams(stages[0][2]), [["r0"]])
        self.assertEqual(self.nonempty_streams(stages[1][2]), [])

    def test_terminal_failed_pending_peer_waits_for_own_forward_and_read(self):
        sched, batch, result, trace = self.fixture(statuses=["PENDING", None])
        req, healthy = batch.reqs
        self.native_retirement(sched, batch, trace)
        ctx = self.attach(sched, batch, result)
        sched._atrium_results = [ctx]
        # A later old-attempt forward still owns the request's destinations.
        req._atrium_attempt.pending_forwards = 2
        sched._atrium_forwards = {
            batch.forward_iter: [(req, req._atrium_attempt)],
            batch.forward_iter + 1: [(req, req._atrium_attempt)],
        }
        sched._reads_quiet = False
        sched.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(req._atrium_attempt.pending_forwards, 1)
        done = sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[Poll.Failed, Poll.Success])
        self.assertEqual(done, [healthy])
        self.assertEqual(sched.disagg_prefill_inflight_queue, [])
        self.assertEqual(sched._atrium_failed_results, [req])
        self.assertEqual(req.metadata_release_count, 0)
        self.assertEqual(self.nonempty_streams(trace), [["r1"]])
        # Empty native inflight queues still advance detached failed rows.
        sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[])
        self.assertTrue(ctx.complete)
        self.assertEqual(req._atrium_attempt.held_rows, 0)
        self.assertEqual(req.metadata_release_count, 0)
        sched._complete_atrium_forward(NS(forward_iter=batch.forward_iter + 1))
        sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[])
        self.assertEqual(req._atrium_attempt.pending_forwards, 0)
        self.assertEqual(req.metadata_release_count, 0)
        sched._reads_quiet = True
        sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[])
        sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[])
        self.assertEqual(sched._atrium_failed_results, [])
        self.assertNotIn(id(req), sched._atrium_active_attempts)
        self.assertEqual(req.metadata_release_count, 1)
        self.assertEqual(req.output_ids, [])
        self.assertEqual([event[1] for event in self.actions(trace, "send")], ["r1"])
        self.assertEqual(self.actions(trace, "sender_abort"), [("sender_abort", "r0")])
        self.assertEqual(self.nonempty_streams(trace), [["r1"], ["r0"]])

    def test_chunk_bootstrap_failure_waits_for_forward_and_dma_without_duplicate_retirement(self):
        for retained_slot in (False, True):
            with self.subTest(retained_slot=retained_slot):
                sched, batch, result, trace = self.fixture(1, ["PENDING"])
                req = batch.reqs[0]
                self.native_retirement(sched, batch, trace)
                req.pending_bootstrap = True
                req.kv.holds_kv = True
                req.inflight_middle_chunks = 1
                req.extend_end = req.tmp_end_idx = 512
                req._atrium_attempt.pending_forwards = 1
                req.disagg_kv_sender.poll = lambda: Poll.Failed
                req._atrium_inflight_slot = retained_slot
                sched.disagg_prefill_inflight_queue = [req] if retained_slot else []
                sched._atrium_forwards = {batch.forward_iter: [(req, req._atrium_attempt)]}
                sched._reads_quiet = False
                sched.attn_cp_cpu_group = sched.attn_tp_cpu_group = object()
                sched.chunked_req = req
                sched.process_prefill_chunk(None, NS(batch_is_full=True))
                self.assertIsNone(sched.chunked_req)
                self.assertIsInstance(req.to_finish, AbortReason)
                self.assertTrue(req.pending_bootstrap)
                self.assertTrue(req.kv.holds_kv)
                self.assertEqual(req.metadata_release_count, 0)
                self.assertEqual(req.kv_release_count, 0)
                self.assertEqual(req._atrium_inflight_slot, retained_slot)
                self.assertEqual(self.actions(trace, "send"), [])
                self.assertEqual(self.nonempty_streams(trace), [])
                self.assertFalse(sched.check_bootstrap(req))
                self.assertFalse(sched.check_bootstrap(req))
                self.assertEqual(sched._atrium_failed_results, [req])
                polls = [Poll.WaitingForInput] if retained_slot else []
                sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=polls)
                self.assertEqual(req.metadata_release_count, 0)
                self.assertEqual(req.kv_release_count, 0)
                # The actual old native result acknowledges its forward and
                # discards its middle payload, without finishing the live read.
                sched.process_batch_result_disagg_prefill(batch, result)
                self.assertEqual(req._atrium_attempt.pending_forwards, 0)
                self.assertEqual(req.inflight_middle_chunks, 0)
                sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=polls)
                self.assertEqual(req.metadata_release_count, 0)
                self.assertEqual(req.kv_release_count, 0)
                sched._reads_quiet = True
                sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=polls)
                sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=polls)
                self.assertEqual(sched._atrium_failed_results, [])
                self.assertFalse(req.pending_bootstrap)
                self.assertEqual(req.metadata_release_count, 1)
                self.assertEqual(req.kv_release_count, 1)
                self.assertEqual(self.actions(trace, "sender_abort"), [("sender_abort", "r0")])
                self.assertEqual(self.nonempty_streams(trace), [["r0"]])
                self.assertEqual(req._atrium_inflight_slot, retained_slot)
                if retained_slot:
                    sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[Poll.Failed])
                    self.assertEqual(sched.disagg_prefill_inflight_queue, [])
                    self.assertFalse(req._atrium_inflight_slot)
                    self.assertEqual(req.metadata_release_count, 1)
                    self.assertEqual(req.kv_release_count, 1)
                    self.assertEqual(self.nonempty_streams(trace), [["r0"]])

    def test_pending_chunked_client_abort_responds_once_and_defers_all_ownership(self):
        sched, batch, result, trace = self.fixture(1, ["PENDING"])
        req = batch.reqs[0]
        self.native_retirement(sched, batch, trace)
        req.pending_bootstrap = True
        req.kv.holds_kv = True
        req.inflight_middle_chunks = 1
        req.extend_end = req.tmp_end_idx = 512
        req._atrium_attempt.pending_forwards = 1
        req.discard_output_reason = AbortReason("cancelled by client", 499)
        req.release_mm_inputs_on_abort = lambda: trace.append(("release_mm", req.rid))
        req.session = NS(streaming=True, abort_req=lambda: trace.append(("session_abort", req.rid)))
        sched._atrium_forwards = {batch.forward_iter: [(req, req._atrium_attempt)]}
        sched._reads_quiet = False
        sched.disaggregation_mode = self.ns["DisaggregationMode"].PREFILL
        sched.chunked_req = sched._pending_chunked_abort_req = req
        sched.send_abort_output = lambda message, request: trace.append(("client_abort", message, request.rid))
        sched.process_pending_chunked_abort()
        sched.process_pending_chunked_abort()
        self.assertIsNone(sched.chunked_req)
        self.assertIsNone(sched._pending_chunked_abort_req)
        self.assertEqual(len(self.actions(trace, "client_abort")), 1)
        self.assertEqual(self.actions(trace, "client_abort")[0][1].finished_reason, req.discard_output_reason.to_json())
        self.assertEqual(req.to_finish.message, "cancelled by client")
        self.assertEqual(sched._atrium_failed_results, [req])
        self.assertFalse(req._atrium_failure_stream_output)
        self.assertTrue(req.pending_bootstrap)
        self.assertTrue(req.kv.holds_kv)
        self.assertEqual(req.metadata_release_count, 0)
        self.assertEqual(req.kv_release_count, 0)
        self.assertEqual(self.actions(trace, "sender_abort"), [])
        self.assertEqual(self.actions(trace, "release_mm"), [])
        self.assertEqual(self.actions(trace, "session_abort"), [])
        # A subsequent transport-failure notification must not restore the
        # suppressed stream or overwrite the client cancellation reason.
        sched.handle_bootstrap_failure(req)
        self.assertEqual(sched._atrium_failed_results, [req])
        self.assertFalse(req._atrium_failure_stream_output)
        self.assertEqual(req.to_finish.message, "cancelled by client")
        sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[])
        self.assertEqual(req.metadata_release_count, 0)
        sched.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(req._atrium_attempt.pending_forwards, 0)
        sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[])
        self.assertEqual(req.metadata_release_count, 0)
        self.assertEqual(req.kv_release_count, 0)
        sched._reads_quiet = True
        sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[])
        sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[])
        self.assertEqual(sched._atrium_failed_results, [])
        self.assertEqual(req.metadata_release_count, 1)
        self.assertEqual(req.kv_release_count, 1)
        self.assertEqual(self.actions(trace, "sender_abort"), [("sender_abort", "r0")])
        self.assertEqual(self.actions(trace, "release_mm"), [("release_mm", "r0")])
        self.assertEqual(self.actions(trace, "session_abort"), [("session_abort", "r0")])
        self.assertEqual(len(self.actions(trace, "cache_finish")), 1)
        self.assertEqual(len(self.actions(trace, "client_abort")), 1)
        self.assertEqual(self.nonempty_streams(trace), [])

    def test_optimistic_successor_reuses_retained_slot_without_read_context(self):
        sched, batch, result, trace = self.fixture(1)
        req = batch.reqs[0]
        req._atrium_attempt = None
        req._atrium_inflight_slot = True
        req._atrium_recompute_pending = True
        sched.disagg_prefill_inflight_queue = [req]
        sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[Poll.WaitingForInput])
        self.assertEqual(sched.disagg_prefill_inflight_queue, [req])
        self.assertEqual(req.metadata_release_count, 0)
        self.assertEqual(self.actions(trace, "send"), [])
        self.assertEqual(self.actions(trace, "retire"), [])
        self.assertEqual(self.nonempty_streams(trace), [])
        sched.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(sched.disagg_prefill_inflight_queue, [req])
        self.assertFalse(req._atrium_recompute_pending)
        self.assertEqual(req.output_ids, [11])
        self.assertEqual(self.actions(trace, "send"), [("send", "r0", {"last_chunk": True})])

    def test_held_optimistic_successor_reuses_retained_slot_on_pass(self):
        sched, batch, result, trace = self.fixture(1, ["PENDING"])
        req = batch.reqs[0]
        req._atrium_inflight_slot = True
        req._atrium_recompute_pending = True
        sched.disagg_prefill_inflight_queue = [req]
        ctx = self.attach(sched, batch, result)
        sched.process_batch_result_disagg_prefill(batch, result)
        sched._atrium_results = [ctx]
        sched.process_disagg_prefill_inflight_queue(pp_consensus_polls=[Poll.WaitingForInput])
        self.assertEqual(sched.disagg_prefill_inflight_queue, [req])
        self.assertEqual(req.output_ids, [])
        self.assertEqual(self.actions(trace, "send"), [])
        self.assertEqual(self.nonempty_streams(trace), [])
        self.resolve(req, "PASS")
        sched.resume_atrium_results()
        sched.resume_atrium_results()
        self.assertTrue(ctx.complete)
        self.assertEqual(sched.disagg_prefill_inflight_queue, [req])
        self.assertFalse(req._atrium_recompute_pending)
        self.assertEqual(req.output_ids, [11])
        self.assertEqual(self.actions(trace, "send"), [("send", "r0", {"last_chunk": True})])

    def test_standard_auxiliary_is_visible_for_each_ready_peer_once(self):
        sched, batch, result, trace = self.fixture(statuses=["PENDING", None])
        seen = []
        result.auxiliary_host_output = NS(consume=lambda b, commits: seen.append((list(b.reqs), tuple(commits))))
        ctx = self.attach(sched, batch, result)
        sched.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0], batch.reqs)
        self.assertIsNone(seen[0][1][0])
        self.assertEqual(seen[0][1][1].token_ids, (22,))
        self.resolve(batch.reqs[0], "PASS")
        sched.process_batch_result_disagg_prefill(ctx.batch, result)
        sched.process_batch_result_disagg_prefill(ctx.batch, result)
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[1][1][0].token_ids, (11,))
        self.assertIsNone(seen[1][1][1])

    def test_auxiliary_miss_never_commits_failed_row(self):
        sched, batch, result, trace = self.fixture(statuses=["PENDING", None])
        seen = []
        result.auxiliary_host_output = NS(consume=lambda b, commits: seen.append(tuple(commits)))
        ctx = self.attach(sched, batch, result)
        sched.process_batch_result_disagg_prefill(batch, result)
        self.resolve(batch.reqs[0], "MISS")
        sched.process_batch_result_disagg_prefill(ctx.batch, result)
        self.assertTrue(ctx.complete)
        self.assertTrue(all(commits[0] is None for commits in seen))
        peer_tokens = [commits[1].token_ids for commits in seen if commits[1] is not None]
        self.assertEqual(peer_tokens, [(22,)])
        self.assertEqual([r.output_ids for r in batch.reqs], [[], [22]])

    def test_two_stages_keep_native_pp_release_alignment(self):
        stage0, batch0, result0, _ = self.fixture(statuses=["PASS", None])
        self.attach(stage0, batch0, result0)
        stage0.process_batch_result_disagg_prefill(batch0, result0)
        relayed = [r.rid for r in stage0.disagg_prefill_inflight_queue]
        polls = ["pending"] * len(relayed)
        namespace = {
            "pp_sync_polls": lambda *args, **kw: (relayed, polls),
            "get_parallel": lambda: NS(pp_rank=1, pp_size=8),
            "P2PTag": NS(DISAGG_RELEASE_PP_SYNC="release"),
            "pp_sync_window": lambda: 1,
        }
        relay = get_method("managers/scheduler_pp_mixin.py", "SchedulerPPMixin", "_pp_pd_relay_prefill_release_polls", namespace)
        for status in ("PENDING", "MISS"):
            stage1, batch1, result1, _ = self.fixture(statuses=[status, None])
            self.attach(stage1, batch1, result1)
            stage1.process_batch_result_disagg_prefill(batch1, result1)
            stage1.pp_group = NS(is_first_rank=False)
            stage1.pp_release_sync_work_list = []
            stage1._pp_stage_release = False
            self.assertEqual(relay(stage1), polls)

    def test_no_read_native_trace_is_unchanged(self):
        sched, batch, result, trace = self.fixture()
        sched.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(trace, [
            ("copy_done",), ("snapshot",), ("tolist", "tokens"), ("logprobs_cpu",),
            ("set_prefill_finished_time", "r0"), ("checkpoint", "r0", {}),
            ("send", "r0", {"last_chunk": True}), ("set_prefill_transfer_queue_entry_time", "r0"),
            ("set_prefill_finished_time", "r1"), ("checkpoint", "r1", {}),
            ("send", "r1", {"last_chunk": True}), ("set_prefill_transfer_queue_entry_time", "r1"),
            ("metrics",), ("health",),
        ])
        self.assertFalse(hasattr(result, "_atrium_prefill_result"))
        self.assertEqual([r.output_ids for r in batch.reqs], [[11], [22]])
        self.assertEqual(sched.disagg_prefill_inflight_queue, batch.reqs)

    def test_timely_pass_read_uses_same_native_optional_payload_path_as_no_read(self):
        traces = []
        for statuses in (None, ["PASS", None]):
            with self.subTest(read_passed=statuses is not None):
                sched, batch, result, trace = self.fixture(statuses=statuses)
                sched.spec_algorithm = NS(is_eagle=lambda: True)
                batch.spec_info = result.next_draft_input = NS(
                    hidden_states=Tensor([100, 200], trace, "hidden"),
                    dsa_topk_indices=Tensor([300, 400], trace, "dsa"),
                    topk_p=[0.1, 0.2], topk_index=[5, 6],
                )
                result.routed_experts_output = NS(finalize=lambda: trace.append(("finalize", "routed")))
                result.indexer_topk_output = NS(finalize=lambda: trace.append(("finalize", "indexer")))
                result.logits_output = NS(sampling_mask_output=object(), next_token_sampling_mask_status=[7, 8])
                result.extend_input_len_per_req = [5, 7]
                result.extend_logprob_start_len_per_req = [1, 3]
                result.auxiliary_host_output = NS(consume=lambda b, commits: trace.append((
                    "auxiliary", tuple(None if commit is None else commit.token_ids for commit in commits),
                )))
                for req in batch.reqs:
                    req.return_logprob = req.return_sampling_mask = True
                    req.grammar = NS(accept_token=lambda token, rid=req.rid: trace.append(("grammar", rid, token)), finished=False)
                if statuses is not None:
                    # The read was armed before launch and reached PASS before
                    # result processing; only its native forward ledger remains.
                    req = batch.reqs[0]
                    req._atrium_attempt.pending_forwards = 1
                    sched._atrium_forwards = {batch.forward_iter: [(req, req._atrium_attempt)]}
                sched.defer_atrium_result = lambda *args: self.fail("timely PASS must not allocate a continuation")
                sched.process_batch_result_disagg_prefill(batch, result)
                self.assertFalse(hasattr(result, "_atrium_prefill_result"))
                self.assertIsNone(sched._atrium_results)
                self.assertEqual(sched._atrium_forwards, {})
                self.assertEqual([req.output_ids for req in batch.reqs], [[11], [22]])
                self.assertEqual(sched.disagg_prefill_inflight_queue, batch.reqs)
                self.assertEqual([event[1] for event in self.actions(trace, "send")], ["r0", "r1"])
                self.assertEqual([event[1] for event in self.actions(trace, "checkpoint")], ["r0", "r1"])
                self.assertEqual(self.actions(trace, "auxiliary"), [("auxiliary", ((11,), (22,)))])
                self.assertEqual(batch.reqs[0].hidden_states_tensor, ("hidden", 0, 100))
                self.assertEqual(batch.reqs[1].output_dsa_topk_indices, ("dsa", 1, 400))
                if statuses is not None:
                    self.assertEqual(batch.reqs[0]._atrium_attempt.pending_forwards, 0)
                    self.assertEqual(batch.reqs[0]._atrium_attempt.held_rows, 0)
                    self.assertTrue(batch.reqs[0]._atrium_inflight_slot)
                traces.append(trace)
        self.assertEqual(traces[0], traces[1])


if __name__ == "__main__":
    unittest.main()
