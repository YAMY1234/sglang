"""An unresolved Atrium read must retain its owner across optimistic yielding.

Execute the native chunk and optimistic-retry methods with CPU host fixtures;
no CUDA, transport, scheduler wait or installed SGLang dependencies are needed.
"""

import ast
from array import array
import logging
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
import unittest


PREFILL = (
    Path(__file__).resolve().parents[3]
    / "python/sglang/srt/disaggregation/prefill.py"
)


class Request:
    pass


class Batch:
    def __init__(self, reqs):
        self.reqs = list(reqs)
        self.chunked_req = None
        self.forward_mode = NS(is_extend=lambda: True)

    def batch_size(self):
        return len(self.reqs)

    def filter_batch(self, reqs_to_exclude):
        self.reqs[:] = [req for req in self.reqs if req not in reqs_to_exclude]


def native_methods(effects):
    tree = ast.parse(PREFILL.read_text())
    klass = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "SchedulerDisaggregationPrefillMixin"
    )
    methods = [
        node
        for node in klass.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {
            "process_prefill_chunk",
            "checkpoint_disagg_prefill",
            "optimistic_release_and_requeue",
            "_atrium_optimistic_retry_ready",
            "arm_atrium_read",
        }
    ]
    for node in methods:
        node.decorator_list = []
    extracted = ast.ClassDef(
        name="Native", bases=[], keywords=[], body=methods, decorator_list=[]
    )
    helpers = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and node.name in {"_atrium_read_identity", "_AtriumPrefillAttempt"}
    ]
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            *helpers,
            extracted,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    namespace = {
        "array": array,
        "logger": logging.getLogger(__name__),
        "park_chunked_prefill_enabled": lambda: False,
        "_send_before_checkpoint": lambda req, cache: False,
        "_uses_write_through_cache": lambda cache: False,
        "is_aborted": lambda req: False,
        "get_disagg": lambda: NS(
            disaggregation_decode_allocation_policy="prefill_start",
            optimistic_prefill_attempts=8,
        ),
        "checkpoint_kv_cache": lambda *args, **kwargs: effects.append("checkpoint"),
        "release_kv_cache": lambda *args, **kwargs: effects.append("release"),
        "CacheRequestOutcome": NS(ABORT="abort"),
    }
    exec(compile(module, str(PREFILL), "exec"), namespace)
    return namespace["Native"]


class OptimisticRetryTests(unittest.TestCase):
    def fixture(self, *, blocked=True, overlap=False, middle=0):
        effects = []
        sched = native_methods(effects)()
        req, healthy = Request(), Request()
        req.__dict__.update(
            rid="read",
            disagg_kv_sender=NS(_atrium_send_blocked=blocked),
            cache_request_handle=NS(attempt_id=4),
            prefix_len=64,
            extend_end=128,
            inflight_middle_chunks=middle,
            pending_bootstrap=True,
            skip_radix_cache_insert=True,
            disagg_deferred_frees=None,
            disagg_settle_deferred=False,
            metadata_buffer_index=9,
            bootstrap_room=77,
            disagg_decode_prefix_len=256,
            start_send_idx=256,
            tmp_end_idx=128,
            prefill_attempt_count=1,
            time_stats=NS(
                reset_prefill_retry_time=lambda: effects.append("reset-time"),
                set_wait_queue_entry_time=lambda: None,
            ),
        )
        req.reset_for_retract = lambda: effects.append("reset-request")

        def advance():
            req.cache_request_handle.attempt_id += 1
            effects.append("advance-attempt")

        req.advance_cache_request_handle = advance
        healthy.rid = "healthy"
        sched.chunked_req = req
        sched._atrium_active_attempts = {}
        sched._atrium_forwards = {}
        sched._atrium_read_quiet = lambda key: True
        sched.enable_overlap = overlap
        sched.waiting_queue = [healthy]
        sched.processed_tokens_counter = 0
        sched.metrics_reporter = NS(enable_metrics=False)
        sched.tree_cache = NS(finish=lambda *args: effects.append("finish-cache"))
        sched.check_bootstrap = lambda req: False
        sched.has_bootstrapped_waiting_req = lambda: True
        sched.clear_pending_chunk_send = lambda req: effects.append("clear-pending-send")
        sched.send_kv_chunk = lambda *args, **kwargs: effects.append("send")
        sched.disagg_prefill_bootstrap_queue = NS(queue=[])
        last = Batch([req, healthy])
        running = NS(batch_is_full=True)
        return sched, req, healthy, last, running, effects

    def passed_attempt(self, sched, req, *, pending=0, held=0):
        identity = ("cache-read", req.cache_request_handle.attempt_id)
        state = NS(
            identity=identity,
            status="PASS",
            held_rows=held,
            pending_forwards=pending,
            reset_done=False,
        )
        req._atrium_attempt = state
        sender = req.disagg_kv_sender
        sender._atrium_send_blocked = False
        sender._atrium_read_attempt = identity
        sender._atrium_read_passed = True
        sender._assert_atrium_unsent = lambda: None
        sched._atrium_active_attempts[id(req)] = req
        return state

    def test_pending_or_miss_keeps_chunk_owner_and_healthy_rows_schedulable(self):
        for status in ("PENDING", "MISS"):
            for overlap, middle in ((False, 0), (True, 0), (True, 2)):
                with self.subTest(status=status, overlap=overlap, middle=middle):
                    sched, req, healthy, last, running, effects = self.fixture(
                        overlap=overlap, middle=middle
                    )
                    req._atrium_attempt = NS(status=status)
                    sender = req.disagg_kv_sender
                    for _ in range(2):
                        sched.process_prefill_chunk(last, running)
                    self.assertIs(sched.chunked_req, req)
                    self.assertEqual(sched.waiting_queue, [healthy])
                    self.assertEqual(last.reqs, [healthy])
                    self.assertFalse(running.batch_is_full)
                    self.assertEqual(effects, [])
                    self.assertIs(req.disagg_kv_sender, sender)
                    self.assertEqual(req.cache_request_handle.attempt_id, 4)
                    self.assertEqual(req.metadata_buffer_index, 9)
                    self.assertEqual(req.bootstrap_room, 77)
                    self.assertEqual(req.disagg_decode_prefix_len, 256)

    def test_direct_optimistic_retry_does_not_release_blocked_owner(self):
        sched, req, healthy, _, _, effects = self.fixture()
        sched.optimistic_release_and_requeue(req)
        self.assertIs(sched.chunked_req, req)
        self.assertEqual(sched.waiting_queue, [healthy])
        self.assertEqual(effects, [])

    def test_deferred_yield_resumes_after_pass_without_losing_request(self):
        sched, req, healthy, last, running, effects = self.fixture()
        sched.process_prefill_chunk(last, running)
        self.assertIs(sched.chunked_req, req)
        self.assertEqual(effects, [])
        req.disagg_kv_sender._atrium_send_blocked = False
        sched.process_prefill_chunk(last, running)
        self.assertIsNone(sched.chunked_req)
        self.assertEqual(sched.waiting_queue, [req, healthy])
        self.assertEqual(sched.waiting_queue.count(req), 1)
        self.assertEqual(effects.count("release"), 1)
        self.assertEqual(effects.count("advance-attempt"), 1)
        self.assertEqual(last.reqs, [healthy])

    def test_no_read_optimistic_yield_retains_native_requeue_behavior(self):
        sched, req, healthy, last, running, effects = self.fixture(blocked=False)
        sched.process_prefill_chunk(last, running)
        self.assertIsNone(sched.chunked_req)
        self.assertEqual(sched.waiting_queue, [req, healthy])
        self.assertEqual(req.cache_request_handle.attempt_id, 5)
        self.assertEqual(req.disagg_decode_prefix_len, 0)
        self.assertEqual(effects.count("release"), 1)

    def test_pass_with_old_forwards_or_held_rows_keeps_owner_until_quiet(self):
        for pending, held in ((1, 0), (0, 1), (1, 1)):
            with self.subTest(pending=pending, held=held):
                sched, req, healthy, last, running, effects = self.fixture(blocked=False)
                state = self.passed_attempt(sched, req, pending=pending, held=held)
                sched.process_prefill_chunk(last, running)
                sched.optimistic_release_and_requeue(req)
                self.assertIs(sched.chunked_req, req)
                self.assertIs(req._atrium_attempt, state)
                self.assertEqual(req.cache_request_handle.attempt_id, 4)
                self.assertEqual(sched.waiting_queue, [healthy])
                self.assertNotIn("release", effects)
                self.assertNotIn("reset-request", effects)
                state.pending_forwards = state.held_rows = 0
                sched.process_prefill_chunk(last, running)
                self.assertIsNone(sched.chunked_req)
                self.assertEqual(sched.waiting_queue, [req, healthy])
                self.assertEqual(effects.count("release"), 1)
                self.assertIsNone(req._atrium_attempt)

    def test_successful_native_retry_clears_markers_and_successor_can_arm(self):
        sched, req, healthy, last, running, effects = self.fixture(blocked=False)
        self.passed_attempt(sched, req)
        sender = req.disagg_kv_sender
        sched.process_prefill_chunk(last, running)
        self.assertIsNone(req._atrium_attempt)
        self.assertIsNone(sender._atrium_read_attempt)
        self.assertIsNone(sender._atrium_read_passed)
        self.assertFalse(sender._atrium_send_blocked)
        self.assertEqual(sched._atrium_active_attempts, {})
        self.assertIs(req.disagg_kv_sender, sender)
        self.assertEqual(req.bootstrap_room, 77)
        self.assertEqual(req.metadata_buffer_index, 9)
        # Native optimistic retry intentionally re-finalizes bootstrap and
        # clears its prefix; read-marker cleanup must preserve that behavior.
        self.assertTrue(req.pending_bootstrap)
        self.assertEqual(req.disagg_decode_prefix_len, 0)

        source = ast.parse(
            (PREFILL.parent / "mooncake/conn.py").read_text()
        )
        klass = next(
            node for node in source.body
            if isinstance(node, ast.ClassDef) and node.name == "MooncakeKVSender"
        )
        begin = next(
            node for node in klass.body
            if isinstance(node, ast.FunctionDef) and node.name == "begin_atrium_read"
        )
        module = ast.Module(body=[begin], type_ignores=[])
        ast.fix_missing_locations(module)
        namespace = {}
        exec(compile(module, "native-sender-begin", "exec"), namespace)
        sender.begin_atrium_read = MethodType(namespace["begin_atrium_read"], sender)
        successor = ("cache-read", 5)
        sched.arm_atrium_read(req, successor)
        self.assertEqual(req._atrium_attempt.identity, successor)
        self.assertEqual(sender._atrium_read_attempt, successor)
        self.assertTrue(sender._atrium_send_blocked)
        self.assertEqual(sched.waiting_queue, [req, healthy])
        self.assertEqual(effects.count("advance-attempt"), 1)

    def test_native_retry_does_not_clear_unresolved_sender_verdict(self):
        sched, req, healthy, last, running, effects = self.fixture(blocked=False)
        state = self.passed_attempt(sched, req)
        req.disagg_kv_sender._atrium_read_passed = None
        sched.process_prefill_chunk(last, running)
        sched.optimistic_release_and_requeue(req)
        self.assertIs(sched.chunked_req, req)
        self.assertIs(req._atrium_attempt, state)
        self.assertEqual(sched.waiting_queue, [healthy])
        self.assertNotIn("release", effects)

    def test_final_retry_keeps_ordered_slot_pending_for_successor(self):
        sched, req, healthy, _, _, effects = self.fixture(blocked=False)
        self.passed_attempt(sched, req)
        sched.chunked_req = None
        req._atrium_inflight_slot = True
        req._atrium_recompute_pending = False
        sched.disagg_prefill_inflight_queue = [healthy, req]
        sched.optimistic_release_and_requeue(req)
        self.assertTrue(req._atrium_inflight_slot)
        self.assertTrue(req._atrium_recompute_pending)
        self.assertEqual(sched.disagg_prefill_inflight_queue, [healthy, req])
        self.assertEqual(sched.waiting_queue, [req, healthy])
        self.assertIsNone(req._atrium_attempt)
        self.assertEqual(effects.count("release"), 1)

    def test_final_retry_does_not_mark_slot_before_held_rows_retire(self):
        sched, req, _, _, _, effects = self.fixture(blocked=False)
        self.passed_attempt(sched, req, held=1)
        req._atrium_inflight_slot = True
        req._atrium_recompute_pending = False
        sched.optimistic_release_and_requeue(req)
        self.assertFalse(req._atrium_recompute_pending)
        self.assertEqual(effects, [])


if __name__ == "__main__":
    unittest.main()
