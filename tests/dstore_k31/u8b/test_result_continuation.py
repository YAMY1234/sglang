"""CPU regressions for the native, original-row Atrium result continuation.

Extract the production continuation and auxiliary helpers, avoiding a desktop
torch/CUDA installation. Assertions cover actual host continuation code; they
do not claim GPU visibility, transport completion, or distributed PP execution.
"""

import ast
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS
import unittest


SRT = Path(__file__).resolve().parents[3] / "python/sglang/srt"


def load_definitions(path, names, namespace):
    tree = ast.parse((SRT / path).read_text())
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            *nodes,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    exec(compile(module, str(SRT / path), "exec"), namespace)


class ResultContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        namespace = {"__name__": __name__, "dataclass": dataclass, "copy": copy}
        load_definitions(
            "managers/auxiliary_output.py",
            {"CommittedTokens", "CompositeHostAuxiliaryOutput"},
            namespace,
        )
        cls.CompositeOutput = namespace["CompositeHostAuxiliaryOutput"]
        # The same native visible-output definition used by the result body.
        path = SRT / "managers/scheduler_components/batch_result_processor.py"
        tree = ast.parse(path.read_text())
        processor = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "SchedulerBatchResultProcessor"
        )
        processor.decorator_list = []
        processor.body = [
            node
            for node in processor.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_visible_output_len"
        ]
        module = ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                ),
                processor,
            ],
            type_ignores=[],
        )
        ast.fix_missing_locations(module)
        exec(compile(module, str(path), "exec"), namespace)
        load_definitions(
            "managers/scheduler_components/batch_result_processor.py",
            {"_AtriumPrefillRow", "AtriumPrefillResult"},
            namespace,
        )
        cls.Continuation = namespace["AtriumPrefillResult"]

    def request(self, rid, status="PASS", *, middle=0, logprob=False):
        return NS(
            rid=rid,
            _atrium_attempt=NS(status=status, held_rows=0, identity=(rid, 3)),
            disagg_kv_sender=NS(resolve_atrium_read=lambda identity, passed: True),
            cache_request_handle=NS(attempt_id=3),
            inflight_middle_chunks=middle,
            extend_end=32,
            origin_input_ids=list(range(64)),
            tmp_end_idx=32,
            output_ids=[],
            finished_len=None,
            return_logprob=logprob,
        )

    def context(self, reqs, *, tokens=None, auxiliary=None, **prepared):
        batch = NS(reqs=reqs, spec_info=object(), other_payload=object())
        result = NS()
        ctx = self.Continuation(batch, result, {r.rid: () for r in reqs})
        sched = NS(chunked_req=None, disagg_prefill_inflight_queue=[])
        ctx.prepare(
            sched,
            dict(
                next_token_ids=tokens or list(range(100, 100 + len(reqs))),
                auxiliary_output_starts=[0] * len(reqs),
                auxiliary_output=auxiliary,
                **prepared,
            ),
        )
        return ctx, sched, batch

    def process(self, ctx, sched):
        """Model only irreversible native row operations after enter allows it."""
        processed = []
        for i, (req, token) in ctx.rows_to_process():
            if not ctx.enter(sched, i):
                continue
            row = ctx.rows[i]
            if row.final:
                req.output_ids.append(token)
                if not row.inflight_enqueued:
                    sched.disagg_prefill_inflight_queue.append(req)
            processed.append(i)
        complete = ctx.finish_pass(sched)
        return processed, complete

    def test_mixed_rows_keep_original_inflight_order_and_commit_once(self):
        first = self.request("held-first", "PENDING")
        second = self.request("ready")
        third = self.request("held-last", "HOLD")
        ctx, sched, _ = self.context([first, second, third])
        self.assertEqual(self.process(ctx, sched), ([1], False))
        self.assertEqual((first._atrium_attempt.held_rows, third._atrium_attempt.held_rows), (1, 1))
        self.assertEqual(
            [r.rid for r in sched.disagg_prefill_inflight_queue],
            [first.rid, second.rid, third.rid],
        )
        self.assertTrue(first._atrium_inflight_slot)
        self.assertTrue(third._atrium_inflight_slot)
        self.assertEqual((first.output_ids, second.output_ids, third.output_ids), ([], [101], []))
        third._atrium_attempt.status = "PASS"
        self.assertEqual(self.process(ctx, sched), ([2], False))
        first._atrium_attempt.status = "PASS"
        self.assertEqual(self.process(ctx, sched), ([0], True))
        self.assertEqual((first._atrium_attempt.held_rows, third._atrium_attempt.held_rows), (0, 0))
        self.assertTrue(ctx.complete)
        self.assertEqual(self.process(ctx, sched), ([], True))
        self.assertEqual([r.rid for r in sched.disagg_prefill_inflight_queue], [first.rid, second.rid, third.rid])
        self.assertEqual((first.output_ids, second.output_ids, third.output_ids), ([100], [101], [102]))

    def test_ragged_offsets_and_original_rows_survive_hold(self):
        reqs = [
            self.request("held", "PENDING", logprob=True),
            self.request("no-logprob"),
            self.request("ready", logprob=True),
        ]
        optional_payload = object()
        ctx, sched, _ = self.context(
            reqs,
            extend_input_len_per_req=[5, 9, 7],
            extend_logprob_start_len_per_req=[2, 0, 3],
            draft_hidden_states_cpu=optional_payload,
            logits_output=optional_payload,
        )
        self.assertEqual([row.logprob_pt for row in ctx.rows], [0, 3, 3])
        self.assertEqual(self.process(ctx, sched), ([1, 2], False))
        reqs[0]._atrium_attempt.status = "PASS"
        self.assertEqual(list(ctx.rows_to_process()), [(0, (reqs[0], 100))])
        self.assertIs(ctx.prepared["draft_hidden_states_cpu"], optional_payload)
        self.assertIs(ctx.prepared["logits_output"], optional_payload)
        # Preparation may be reached again by the native entry; no rematerialization.
        ctx.prepare(sched, {"next_token_ids": [999]})
        self.assertEqual(ctx.prepared["next_token_ids"], [100, 101, 102])

    def test_middle_chunk_accounting_and_send_end_are_frozen(self):
        req = self.request("middle", "PENDING", middle=1)
        ctx, sched, _ = self.context([req])
        self.assertEqual(self.process(ctx, sched), ([], False))
        self.assertEqual(req.inflight_middle_chunks, 0)
        self.assertEqual(self.process(ctx, sched), ([], False))
        req.inflight_middle_chunks = 2
        req.tmp_end_idx = 64
        req.extend_end = 64
        sched.chunked_req = req
        req._atrium_attempt.status = "PASS"
        self.assertEqual(self.process(ctx, sched), ([0], True))
        self.assertEqual(req.inflight_middle_chunks, 2)
        self.assertFalse(ctx.rows[0].final)
        self.assertFalse(ctx.rows[0].still_chunking)
        self.assertEqual(ctx.rows[0].end_idx, 32)
        self.assertEqual(req.output_ids, [])

    def test_miss_discards_payload_but_retry_owns_placeholder_removal(self):
        req = self.request("miss", "PENDING")
        ctx, sched, _ = self.context([req])
        self.process(ctx, sched)
        req._atrium_attempt.status = "MISS"
        self.assertEqual(self.process(ctx, sched), ([], True))
        self.assertEqual(req.output_ids, [])
        self.assertEqual(sched.disagg_prefill_inflight_queue, [req])
        self.assertEqual(req._atrium_attempt.held_rows, 0)

    def test_initial_miss_reserves_same_final_membership_as_hold(self):
        req = self.request("miss", "MISS")
        ctx, sched, _ = self.context([req])
        self.assertEqual(self.process(ctx, sched), ([], True))
        self.assertEqual(sched.disagg_prefill_inflight_queue, [req])
        self.assertEqual(req._atrium_attempt.held_rows, 0)

    def test_old_attempt_cannot_mutate_successor_accounting(self):
        req = self.request("old", "PENDING", middle=1)
        ctx, sched, _ = self.context([req])
        req.cache_request_handle = NS(attempt_id=4)
        req._atrium_attempt = NS(status="PASS")
        req.inflight_middle_chunks = 9
        self.assertEqual(self.process(ctx, sched), ([], True))
        self.assertEqual(req.inflight_middle_chunks, 9)
        self.assertEqual(req.output_ids, [])

    def test_incremental_auxiliary_commits_each_token_once_with_full_alignment(self):
        calls = []
        output = NS(consume=lambda batch, commits: calls.append((batch, commits)))
        first = self.request("ready")
        second = self.request("held", "PENDING")
        third = self.request("miss", "MISS")
        ctx, sched, batch = self.context([first, second, third], auxiliary=output)
        self.assertEqual(self.process(ctx, sched), ([0], False))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1][0].token_ids, (100,))
        self.assertEqual(calls[0][1][1:], (None, None))
        first.output_ids.append(999)  # Later output must not enter this result's commits.
        batch.reqs = [third]  # Scheduler reuse must not change callback alignment.
        second._atrium_attempt.status = "PASS"
        self.assertEqual(self.process(ctx, sched), ([1], True))
        self.process(ctx, sched)
        self.assertEqual(len(calls), 2)
        callback_batch, commits = calls[1]
        self.assertEqual(callback_batch.reqs, [first, second, third])
        self.assertIs(callback_batch.spec_info, batch.spec_info)
        self.assertEqual((commits[0], commits[1].token_ids, commits[2]), (None, (101,), None))
        self.assertEqual(ctx.commits[0].token_ids, (100,))

    def test_native_composite_consumes_sparse_commits_without_holding_ready_peer(self):
        calls = [[], []]
        outputs = tuple(
            NS(consume=lambda batch, commits, log=log: log.append((batch, commits)))
            for log in calls
        )
        first = self.request("ready")
        second = self.request("held", "PENDING")
        ctx, sched, _ = self.context(
            [first, second], auxiliary=self.CompositeOutput(outputs)
        )
        self.assertEqual(self.process(ctx, sched), ([0], False))
        for log in calls:
            self.assertEqual(len(log), 1)
            self.assertEqual(log[0][1][0].token_ids, (100,))
            self.assertIsNone(log[0][1][1])
        second._atrium_attempt.status = "PASS"
        self.assertEqual(self.process(ctx, sched), ([1], True))
        self.process(ctx, sched)
        for log in calls:
            self.assertEqual(len(log), 2)
            self.assertIsNone(log[1][1][0])
            self.assertEqual(log[1][1][1].token_ids, (101,))

    def test_single_held_row_can_keep_opaque_auxiliary_once_only(self):
        calls = []
        output = NS(consume=lambda batch, commits: calls.append(commits))
        req = self.request("held", "PENDING")
        ctx, sched, _ = self.context([req], auxiliary=output)
        self.assertEqual(self.process(ctx, sched), ([], False))
        self.assertEqual(calls, [])
        req._atrium_attempt.status = "PASS"
        self.assertEqual(self.process(ctx, sched), ([0], True))
        self.process(ctx, sched)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0].token_ids, (100,))

    def test_ready_mixed_rows_keep_opaque_auxiliary_once_only(self):
        calls = []
        output = NS(consume=lambda batch, commits: calls.append(commits))
        reqs = [self.request("ready"), self.request("miss", "MISS")]
        ctx, sched, _ = self.context(reqs, auxiliary=output)
        self.assertEqual(self.process(ctx, sched), ([0], True))
        self.process(ctx, sched)
        self.assertEqual(len(calls), 1)
        self.assertEqual((calls[0][0].token_ids, calls[0][1]), ((100,), None))

    def test_real_transfer_failure_discards_held_result_after_verdict_pass(self):
        req = self.request("failed", "PENDING")
        ctx, sched, _ = self.context([req])
        self.assertEqual(self.process(ctx, sched), ([], False))
        req._atrium_transfer_failed = True
        req._atrium_attempt.status = "PASS"
        self.assertEqual(self.process(ctx, sched), ([], True))
        self.assertEqual(req.output_ids, [])
        self.assertEqual(req._atrium_attempt.held_rows, 0)

    def test_normal_rows_keep_payload_objects_and_native_indices(self):
        reqs = [self.request("a"), self.request("b")]
        ctx, sched, _ = self.context(reqs, tokens=[71, 72])
        self.assertEqual(self.process(ctx, sched), ([0, 1], True))
        self.assertEqual([r.output_ids for r in reqs], [[71], [72]])
        self.assertEqual(sched.disagg_prefill_inflight_queue, reqs)


if __name__ == "__main__":
    unittest.main()
