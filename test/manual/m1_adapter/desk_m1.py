#!/usr/bin/env python3
"""CPU checks of the actual M1 adapter methods, with a deterministic stream model.

No CUDA/torch import or compiler is used. The model distinguishes host clock,
forward-stream order and independently completing native loads. Native posting is
an explicit stand-in: this does not prove the future Atrium implementation.
"""

import ast
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from m1_test_support import adapter_env, extract_methods, queue_batch, source_root, verdict_adapter


class Ids(list):
    def numel(self):
        return len(self)


class Clock:
    def __init__(self):
        self.host = 0
        self.forward = 0
        self.syncs = 0


class Pool:
    kda_fold_pending = None

    def __init__(self, clock):
        self.clock = clock
        self.writes = {}
        self.copies = []

    def write(self, slot, values, at):
        self.writes.setdefault(slot, []).append((at, list(values)))

    def read(self, slot, at):
        entries = [x for x in self.writes.get(slot, []) if x[0] <= at]
        return max(enumerate(entries), key=lambda x: (x[1][0], x[0]))[1][1][:] if entries else [0, 0, 0]

    def copy_from(self, src, dst):
        for source, target in zip(src, dst):
            self.write(target, self.read(source, self.clock.forward), self.clock.forward)
        self.copies.append(("all", self.clock.forward))

    def copy_slot_side_state(self, src, dst):
        for source, target in zip(src, dst):
            values = self.read(target, self.clock.forward)
            values[2] = self.read(source, self.clock.forward)[2]
            self.write(target, values, self.clock.forward)
        self.copies.append(("side", self.clock.forward))

    def copy_layer_slots(self, layer, src, dst):
        for source, target in zip(src, dst):
            values = self.read(target, self.clock.forward)
            values[layer] = self.read(source, self.clock.forward)[layer]
            self.write(target, values, self.clock.forward)
        self.copies.append((layer, self.clock.forward))


class Counter:
    consumer_index = 0

    def __init__(self, clock, load_at=10, drop_wait=False):
        self.clock, self.load_at, self.drop_wait = clock, load_at, drop_wait
        self.calls = []

    def wait_until(self, layer):
        self.calls.append(layer)
        if not self.drop_wait:
            # Future Atrium native counter contract: enqueue a GPU dependency;
            # there is no host wait here, including if posting has not finished.
            self.clock.forward = max(self.clock.forward, self.load_at)


def make_pool(cow, external=True, per_layer=False, drop_wait=False):
    clock = Clock()
    state = Pool(clock)
    state.write(1, [3, 5, 7], 0)
    state.write(1, [11, 13, 17], 5)  # prior forward's writes precede the COW
    state.write(3, [19, 23, 29], 10)  # independent load into private slot 3
    clock.forward = 5
    counter = Counter(clock, drop_wait=drop_wait)
    pool = SimpleNamespace(
        mamba_pool=state, layer_transfer_counter=counter,
        _external_linker_cow_counter=counter if external else Counter(clock),
        _pending_cow=None, _cow_per_layer_logged=False,
        mamba_map={40: 0, 41: 1}, start_layer=40,
    )
    funcs = extract_methods(
        source_root(), "mem_cache/memory_pool.py", "HybridReqToTokenPool",
        ["copy_mamba_state", "mamba2_layer_index"],
        {"envs": adapter_env(cow=cow, per_layer=per_layer), "MambaPool": Pool},
    )
    for name, func in funcs.items():
        setattr(pool, name, types.MethodType(func, pool))
    return pool, clock, counter


class TestCow(unittest.TestCase):
    def execute(self, cow, external=True, per_layer=False, drop_wait=False, source=1):
        pool, clock, counter = make_pool(cow, external, per_layer, drop_wait)
        pool.copy_mamba_state(Ids([source]), Ids([2]))
        before_layer = (clock.host, clock.forward, list(counter.calls))
        outputs = []
        for layer in (40, 41):
            ix = pool.mamba2_layer_index(layer)
            outputs.append((pool.mamba_pool.read(2, clock.forward)[ix],
                            pool.mamba_pool.read(3, clock.forward)[ix]))
        return outputs, before_layer, pool, clock, counter

    def test_bypass_same_bytes_and_no_host_wait(self):
        for per_layer in (False, True):
            baseline = self.execute(False, per_layer=per_layer)
            changed = self.execute(True, per_layer=per_layer)
            self.assertEqual(baseline[0], [(11, 19), (13, 23)])
            self.assertEqual(changed[0], baseline[0])
            self.assertEqual(changed[1], (0, 5, []))
            self.assertEqual(changed[3].host, 0)
            self.assertEqual(changed[3].syncs, 0)
            self.assertEqual(changed[4].calls, [0, 1])
            self.assertGreaterEqual(changed[3].forward, 10)
            self.assertEqual(changed[2].mamba_pool.read(2, 10), [11, 13, 17])

    def test_default_and_internal_hicache_keep_gate(self):
        for cow, external in ((False, True), (True, False), (False, False)):
            result = self.execute(cow, external)
            self.assertEqual(result[1][1:], (10, [1]))
            self.assertEqual(result[0], [(11, 19), (13, 23)])

    def test_empty_cow_does_not_wait(self):
        pool, clock, counter = make_pool(True)
        pool.copy_mamba_state(Ids(), Ids())
        self.assertEqual(counter.calls, [])
        self.assertEqual(pool.mamba_pool.copies, [])

    def test_negative_removed_layer_wait_reads_unloaded_state(self):
        result = self.execute(True, drop_wait=True)
        self.assertEqual(result[0], [(11, 0), (13, 0)])
        self.assertNotEqual(result[0], [(11, 19), (13, 23)])

    def test_negative_cow_from_load_slot_violates_precondition(self):
        # Shows why only the external-linker private-slot path may skip the gate.
        baseline = self.execute(False, source=3)
        changed = self.execute(True, source=3)
        self.assertEqual(baseline[0], [(19, 19), (23, 23)])
        self.assertEqual(changed[0], [(0, 19), (0, 23)])


class Scalar:
    def __init__(self, values):
        self.values = values

    def item(self):
        return self.values[0]


FAKE_TORCH = SimpleNamespace(
    tensor=lambda values, **kwargs: Scalar(values), int="int",
    distributed=SimpleNamespace(ReduceOp=SimpleNamespace(MIN="min")),
)


class Backend:
    def __init__(self, clock):
        self.clock = clock
        self.index = -1
        self.finishes = []
        self.results = {}

    def start_layer_wise_loading(self):
        self.index += 1
        return self.index

    def finish_layer_wise_loading(self, index):
        self.finishes.append(index)
        complete_at, landed = self.results[index]
        if self.clock.host < complete_at:
            self.clock.syncs += 1
            self.clock.host = complete_at
        return landed

    def cancel_queued_load(self, rid):
        return True


class TestResultVerdict(unittest.TestCase):
    def rig(self, deferred=True):
        clock = Clock()
        backend = Backend(clock)
        wrapper, cache, scheduler, reductions = verdict_adapter(
            source_root(), backend, FAKE_TORCH, deferred=deferred)
        return clock, backend, wrapper, scheduler, reductions

    def test_deferred_launch_returns_pending_result_matches_legacy(self):
        for landed in (True, False):
            outcomes = []
            for deferred in (False, True):
                clock, backend, wrapper, sched, reductions = self.rig(deferred)
                batch = queue_batch(wrapper, "request")
                backend.results[batch.hicache_consumer_index] = (10, landed)
                sched._finish_external_linker_batch(batch, at_result=False)
                if deferred:
                    self.assertEqual((clock.host, clock.syncs, backend.finishes), (0, 0, []))
                    self.assertTrue(wrapper.has_pending_load("request"))
                else:
                    # Negative control: the legacy call does block at launch.
                    self.assertEqual((clock.host, clock.syncs), (10, 1))
                # Forward's real data dependency is the GPU layer wait. The
                # result boundary follows it, independent of verdict timing.
                clock.forward = max(clock.forward, 10)
                clock.host = clock.forward
                sched._finish_external_linker_batch(batch, at_result=True)
                outcomes.append((batch.reqs[0].skip_radix_cache_insert,
                                 batch.reqs[0].discard_output_reason, reductions))
                self.assertEqual(backend.finishes, [batch.hicache_consumer_index])
                self.assertEqual(wrapper.private_load_indices, {})
                self.assertEqual(wrapper.pending_load_indices, {})
            self.assertEqual(outcomes[0], outcomes[1])

    def test_exact_batch_index_with_two_pending_forwards(self):
        clock, backend, wrapper, sched, reductions = self.rig()
        first = queue_batch(wrapper, "first")
        second = queue_batch(wrapper, "second")
        backend.results = {first.hicache_consumer_index: (10, False),
                           second.hicache_consumer_index: (20, True)}
        for batch in (first, second):
            sched._finish_external_linker_batch(batch, at_result=False)
        self.assertEqual(backend.finishes, [])
        clock.host = 10
        sched._finish_external_linker_batch(first, at_result=True)
        self.assertEqual(backend.finishes, [first.hicache_consumer_index])
        self.assertTrue(first.reqs[0].skip_radix_cache_insert)
        self.assertFalse(second.reqs[0].skip_radix_cache_insert)
        self.assertEqual(wrapper.load_rids(second.hicache_consumer_index), {"second"})
        self.assertTrue(wrapper.has_pending_load("second"))
        self.assertIn("second", wrapper.private_load_indices)
        clock.host = 20
        sched._finish_external_linker_batch(second, at_result=True)
        self.assertEqual(backend.finishes, [first.hicache_consumer_index, second.hicache_consumer_index])
        self.assertEqual(reductions, [0, 1])
        self.assertEqual(clock.syncs, 0)
        self.assertEqual(wrapper.pending_load_batches, {})

    def test_exceptional_release_quiesces_once_preserves_result(self):
        clock, backend, wrapper, sched, reductions = self.rig()
        batch = queue_batch(wrapper, "aborted", "peer")
        backend.results[batch.hicache_consumer_index] = (10, False)
        wrapper.release_request("aborted")
        self.assertEqual((clock.host, clock.syncs), (10, 1))
        self.assertEqual(reductions, [])
        self.assertNotIn("aborted", wrapper.private_load_indices)
        self.assertIn("peer", wrapper.private_load_indices)
        sched._finish_external_linker_batch(batch, at_result=True)
        self.assertEqual(backend.finishes, [batch.hicache_consumer_index])
        self.assertEqual(reductions, [0])
        self.assertTrue(all(req.skip_radix_cache_insert for req in batch.reqs))
        self.assertEqual(wrapper.completed_load_results, {})

    def test_failed_chunk_marks_pending_abort(self):
        clock, backend, wrapper, sched, reductions = self.rig()
        batch = queue_batch(wrapper, "chunk")
        backend.results[batch.hicache_consumer_index] = (10, False)
        sched.chunked_req = batch.reqs[0]
        clock.host = 10
        sched._finish_external_linker_batch(batch, at_result=True)
        self.assertIs(sched._pending_chunked_abort_req, batch.reqs[0])
        self.assertEqual(batch.reqs[0].to_finish, batch.reqs[0].discard_output_reason)

    def test_negative_latest_index_attributes_wrong_verdict(self):
        clock, backend, wrapper, sched, reductions = self.rig()
        first = queue_batch(wrapper, "first")
        second = queue_batch(wrapper, "second")
        backend.results = {first.hicache_consumer_index: (10, False),
                           second.hicache_consumer_index: (20, True)}
        # Plant the old singleton-index failure: processing first with latest.
        first.hicache_consumer_index = second.hicache_consumer_index
        clock.host = 20
        sched._finish_external_linker_batch(first, at_result=True)
        self.assertFalse(first.reqs[0].skip_radix_cache_insert)
        self.assertTrue(wrapper.has_pending_load("first"))
        self.assertFalse(wrapper.has_pending_load("second"))

    def test_schedule_batch_copy_snapshots_load_index(self):
        source = Path(source_root()) / "python/sglang/srt/managers/schedule_batch.py"
        cls = next(n for n in ast.parse(source.read_text()).body
                   if isinstance(n, ast.ClassDef) and n.name == "ScheduleBatch")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "copy")
        attrs = {n.attr for n in ast.walk(method) if isinstance(n, ast.Attribute)
                 and isinstance(n.value, ast.Name) and n.value.id == "self"}
        original = SimpleNamespace(**{name: None for name in attrs})
        original.reqs = [object()]
        original.hicache_consumer_index = 7
        func = extract_methods(source_root(), "managers/schedule_batch.py", "ScheduleBatch",
                               ["copy"], {"ScheduleBatch": SimpleNamespace})["copy"]
        snapshot = func(original)
        original.hicache_consumer_index = 8
        original.reqs.append(object())
        self.assertEqual(snapshot.hicache_consumer_index, 7)
        self.assertEqual(len(snapshot.reqs), 1)

    def test_result_hook_precedes_output_and_launch_uses_phase_guard(self):
        tree = ast.parse((Path(source_root()) / "python/sglang/srt/managers/scheduler.py").read_text())
        scheduler = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
        methods = {n.name: n for n in scheduler.body if isinstance(n, ast.FunctionDef)}
        first = methods["process_batch_result"].body[0]
        self.assertIsInstance(first, ast.Expr)
        self.assertEqual(first.value.func.attr, "_finish_external_linker_batch")
        self.assertTrue(first.value.keywords[0].value.value)
        calls = [n for n in ast.walk(methods["run_batch"]) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == "_finish_external_linker_batch"]
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0].keywords[0].value.value)


class TestPendingConsumers(unittest.TestCase):
    def rig(self):
        clock = Clock()
        backend = Backend(clock)
        wrapper, cache, scheduler, reductions = verdict_adapter(source_root(), backend, FAKE_TORCH)
        batch = queue_batch(wrapper, "pending")
        backend.results[batch.hicache_consumer_index] = (10, True)
        return clock, backend, wrapper, cache, scheduler, batch

    def test_checkpoint_stays_private_then_success_allows_session_and_tree(self):
        clock, backend, wrapper, cache, scheduler, batch = self.rig()
        req = batch.reqs[0]
        req.finished = lambda: False
        calls = []
        cache.session = SimpleNamespace(try_checkpoint=lambda *a, **k: calls.append("session") or False)
        cache._checkpoint_into_tree = lambda *a, **k: calls.append("tree")
        funcs = extract_methods(
            source_root(), "mem_cache/unified_radix_cache.py", "UnifiedRadixCache",
            ["checkpoint", "checkpoint_into_tree"],
            {"rank_consensus": lambda **kwargs: lambda function: function},
        )
        for name, func in funcs.items():
            setattr(cache, name, types.MethodType(func, cache))
        cache.checkpoint(req, up_to=128)
        cache.checkpoint_into_tree(req, up_to=128)
        self.assertEqual(calls, [])
        self.assertIn(req.rid, wrapper.private_load_indices)
        clock.host = 10
        scheduler._finish_external_linker_batch(batch, at_result=True)
        cache.checkpoint(req, up_to=128)
        self.assertEqual(calls, ["session", "tree"])

    def test_send_and_early_callback_preserve_pending_request(self):
        clock, backend, wrapper, cache, scheduler, batch = self.rig()
        req = batch.reqs[0]
        req.disagg_kv_sender = SimpleNamespace(_early_send_wait_event=None)
        calls = []
        scheduler._send_kv_chunk = lambda *a, **k: calls.append(k)
        scheduler._settle_early_sent_last_chunk = lambda *a, **k: False
        scheduler.kv_checksum_computer = None
        scheduler._pp_pd_local_placeholder = False
        scheduler.disagg_prefill_early_sent_rids = set()
        scheduler.disagg_prefill_early_send_stats = {"early": 0, "waited": 0}
        funcs = extract_methods(
            source_root(), "disaggregation/prefill.py", "SchedulerDisaggregationPrefillMixin",
            ["send_kv_chunk", "_pp_pd_send_last_chunk_early"],
            {"envs": adapter_env(finish=True)},
        )
        for name, func in funcs.items():
            setattr(scheduler, name, types.MethodType(func, scheduler))
        event = object()
        scheduler.send_kv_chunk(req, last_chunk=True, end_idx=128)
        scheduler._pp_pd_send_last_chunk_early(req, event, 42)
        self.assertEqual(calls, [])
        self.assertIsNone(req.disagg_kv_sender._early_send_wait_event)
        self.assertEqual(scheduler.disagg_prefill_early_sent_rids, set())
        self.assertEqual(scheduler.disagg_prefill_early_send_stats["early"], 0)
        clock.host = 10
        scheduler._finish_external_linker_batch(batch, at_result=True)
        scheduler.send_kv_chunk(req, last_chunk=True, end_idx=128)
        scheduler._pp_pd_send_last_chunk_early(req, event, 42)
        self.assertEqual(len(calls), 2)
        self.assertIs(req.disagg_kv_sender._early_send_wait_event, event)
        self.assertEqual(scheduler.disagg_prefill_early_sent_rids, {req.rid})

    def test_failed_chunk_drains_forward_before_request_row_release(self):
        calls = []
        reason = SimpleNamespace(message="load failed", status_code=503,
                                 to_json=lambda: {"reason": "load failed"})
        req = SimpleNamespace(
            rid="failed", discard_output_reason=reason, to_finish=reason,
            time_stats=SimpleNamespace(trace_ctx=SimpleNamespace(abort=lambda **k: calls.append("trace"))),
        )
        scheduler = SimpleNamespace(
            _pending_chunked_abort_req=req, chunked_req=req,
            enable_unified_cache_external_linker=True,
            forward_stream=SimpleNamespace(synchronize=lambda: calls.append("forward_drained")),
            disaggregation_mode="ordinary", tree_cache=object(),
            _release_aborted_request=lambda request: calls.append("release_abort"),
            send_abort_output=lambda *a, **k: calls.append("abort_output"),
        )
        func = extract_methods(
            source_root(), "managers/scheduler.py", "Scheduler", ["process_pending_chunked_abort"],
            {"envs": adapter_env(finish=True), "DisaggregationMode": SimpleNamespace(PREFILL="prefill"),
             "prepare_abort": lambda *a, **k: calls.append("prepare_abort"),
             "release_kv_cache": lambda *a, **k: calls.append("release_row"),
             "_make_abort_req": lambda *a, **k: object()},
        )["process_pending_chunked_abort"]
        func(scheduler)
        self.assertLess(calls.index("forward_drained"), calls.index("release_abort"))
        self.assertLess(calls.index("forward_drained"), calls.index("release_row"))
        self.assertEqual(calls.count("forward_drained"), 1)
        self.assertIsNone(scheduler.chunked_req)
        self.assertIsNone(scheduler._pending_chunked_abort_req)
        calls.clear()
        func(scheduler)  # normal pass: no pending failure, no sync or release
        self.assertEqual(calls, [])

    def test_unquiescent_backend_exception_does_not_return_row_or_private_slots(self):
        clock, backend, wrapper, cache, scheduler, batch = self.rig()
        calls = []
        req = batch.reqs[0]
        req.finished = lambda: False
        cache.cache_controller = None
        cache.session = SimpleNamespace(try_cache_finished_req=lambda request: calls.append("release_row"))

        def failed_finish(index):
            calls.append("backend_error")
            raise RuntimeError("unquiescent transport; writes may remain")

        backend.finish_layer_wise_loading = failed_finish
        func = extract_methods(source_root(), "mem_cache/unified_radix_cache.py", "UnifiedRadixCache",
                               ["claim_kv_row"], {})["claim_kv_row"]
        with self.assertRaisesRegex(RuntimeError, "unquiescent"):
            func(cache, req)
        self.assertEqual(calls, ["backend_error"])
        self.assertIn(req.rid, wrapper.private_load_indices)
        self.assertTrue(wrapper.has_pending_load(req.rid))
        self.assertEqual(wrapper.completed_load_results, {})


if __name__ == "__main__":
    print(f"source={source_root()}; model=CPU stream ordering (no timing claim)")
    unittest.main(verbosity=2)
