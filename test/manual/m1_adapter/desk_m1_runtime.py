#!/usr/bin/env python3
"""CPU checks of whole-M1 admission, using real engine methods and fake events.

The native backend double models e4baaa45 start(): consume current queued loads
under the old poster, then read the control for the *next* load batch.
"""

import ast
import builtins
import importlib.util
import json
import logging
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import types
import unittest
from collections import deque
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from m1_test_support import extract_methods, queue_batch, source_root, verdict_adapter
from desk_m1 import Backend, Clock, FAKE_TORCH, Ids, make_pool

SRC = Path(source_root())
spec = importlib.util.spec_from_file_location(
    "m1_runtime_control", SRC / "python/sglang/srt/model_executor/r1210_control.py"
)
control = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = control
spec.loader.exec_module(control)


class Hold:
    def __init__(self, events):
        self.events = events
        self.armed = False
        self.launch = self.passed = self.n = 0
        self.returned = self.urgent = self.urgent_wait = 0

    def set(self, armed=None, **kwargs):
        if armed is not None:
            self.events.append(("hold", armed))
            self.armed = armed

    def drain(self):
        self.events.append(("release", self.armed))
        return []


class KV:
    def __init__(self, events):
        self.hold = Hold(events)
        self.staged_pages = []
        self.num_staged_pages = 0


class Slots:
    def __init__(self, events):
        self.hold = Hold(events)
        self.free_slots = []


tree = ast.parse((SRC / "python/sglang/srt/managers/pp_f2_switch.py").read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "F2Switch")
module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
ast.fix_missing_locations(module)
scope = dict(json=json, logging=logging, os=os, socket=socket, time=time, deque=deque,
             logger=logging.getLogger("m1-runtime-test"), STAT_INTERVAL_S=10,
             get_parallel=lambda: NS(pp_rank=0), PagedTokenToKVPoolAllocator=KV,
             MambaSlotAllocator=Slots, torch=NS(cat=lambda x: sum(x, [])))
exec(compile(module, "pp_f2_switch.py", "exec"), scope)
F2Switch = scope["F2Switch"]


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "group.json"
        self.native = Path(self.tmp.name) / "native-{pid}.txt"
        self.env = patch.dict(os.environ, {"ATRIUM_SGL_P_NATIVE_POST_FILE": str(self.native)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.ctl = control.R1210Control(str(self.path), 0, False, "")
        self.events = []
        self.core = NS(fence=object(), native_post=False, stats={}, lstats={},
                       counter=NS(stats={}), poster=object(), failure=None)
        self.wrapper = NS(cache_linker=NS(core=self.core), _finish_at_result=True,
                          quiesce_pending_loads=lambda: self.events.append(("loads_done",)))
        self.kv, self.slots = KV(self.events), Slots(self.events)
        self.sched = NS(tree_cache=NS(linker=self.wrapper), token_to_kv_pool_allocator=self.kv,
                        req_to_token_pool=NS(mamba_allocator=self.slots),
                        schedule_stream=object(), forward_ct=0)
        self.sw = F2Switch(str(self.path), self.sched)
        self.write("off", "OFF1")

    def write(self, mode, arm):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"arm": arm, control.M1: mode,
                                   control.H8: "0", control.INDEXER: ""}))
        tmp.replace(self.path)

    def prepare(self):
        return self.ctl.prepare_batch(self.sched.forward_ct + 1, self.sw)

    def launch(self, state, load=True):
        # Queue-time poster selection, then start()'s next-batch file poll.
        self.assertEqual(state.m1, self.core.native_post)
        if load:
            self.events.append(("load", state.arm, self.core.native_post))
            self.core.native_post = Path(self.ctl.native_file).read_text().strip() == "1"
        self.sched.forward_ct += 1
        fwd = self.sched.forward_ct
        self.kv.hold.launch = self.slots.hold.launch = fwd
        event = NS(synchronize=lambda: self.events.append(("forward_done", fwd)))
        self.sw.inflight.append((fwd, event))

    def test_off_on_off_is_one_old_batch_then_atomic_drain_and_commit(self):
        off = self.prepare()
        self.launch(off)
        self.write("on", "ON")
        boundary = self.prepare()
        self.assertEqual((boundary.arm, boundary.m1, self.sw.state), ("OFF1", False, "A"))
        self.launch(boundary)
        on = self.prepare()
        self.assertEqual((on.arm, on.m1, self.sw.state), ("ON", True, "B"))
        self.assertTrue(self.wrapper.cache_linker.engine_load_fence_free_safe)
        self.assertTrue(self.wrapper._finish_at_result)
        self.assertTrue(self.sched.req_to_token_pool._m1_cow_no_wait)
        self.assertLess(self.events.index(("hold", True)), self.events.index(("forward_done", 1)))
        self.launch(on)
        self.write("off", "OFF2")
        boundary = self.prepare()
        self.assertEqual((boundary.arm, boundary.m1), ("ON", True))
        self.launch(boundary)
        off2 = self.prepare()
        self.assertEqual((off2.arm, off2.m1, self.sw.state), ("OFF2", False, "A"))
        self.assertFalse(self.wrapper.cache_linker.engine_load_fence_free_safe)
        self.assertFalse(self.wrapper._finish_at_result)
        self.assertFalse(self.sched.req_to_token_pool._m1_cow_no_wait)
        self.assertLess(self.events.index(("forward_done", 4)), self.events.index(("release", False)))
        self.assertTrue(on.m1)  # older immutable result snapshot survives OFF2

    def test_pending_document_survives_fast_reverse_write(self):
        self.prepare()
        self.write("on", "ON")
        pending = self.prepare()
        self.write("off", "OFF2")
        self.assertFalse(self.prepare().m1)
        self.launch(pending)
        on = self.prepare()
        self.assertEqual((on.arm, on.m1), ("ON", True))
        self.launch(on)
        old = self.prepare()  # now the reverse request is read
        self.assertTrue(old.m1)
        self.launch(old)
        self.assertEqual((self.prepare().arm, self.sw.m1), ("OFF2", False))

    def test_no_load_keeps_transition_pending_and_no_ack(self):
        self.prepare()
        self.write("on", "ON")
        for _ in range(3):
            old = self.prepare()
            self.launch(old, load=False)
            self.assertEqual((old.arm, old.m1), ("OFF1", False))
        self.assertIsNotNone(self.ctl._pending)
        self.assertNotIn(("loads_done",), self.events)

    def test_forward_reuses_snapshot_without_repoll(self):
        old = self.prepare()
        self.write("on", "ON")
        batch = NS(k31_r1210=old, extend_num_tokens=4, extend_prefix_lens_cpu=[8])
        self.assertIs(self.ctl.begin_forward(batch, 1), old)
        self.assertIsNone(self.ctl._pending)
        self.assertEqual(self.ctl.counts["new_tokens"], 4)

    def test_model_warmup_uses_boot_off_without_scheduler(self):
        self.write("on", "ON")
        batch = NS(extend_num_tokens=4, extend_prefix_lens_cpu=[])
        state = self.ctl.begin_forward(batch, 1)
        self.assertEqual((state.arm, state.m1), ("boot", False))
        self.assertIsNone(self.ctl._pending)

    def test_initial_boot_arm_initializes_and_acks_whole_m1(self):
        self.write("off", "boot")  # exactly matches the controller's boot tuple
        with self.assertLogs(control.logger, level="INFO") as records:
            state = self.prepare()
        self.assertEqual((state.arm, state.m1, self.sw.m1), ("boot", False, False))
        self.assertFalse(self.wrapper._finish_at_result)
        self.assertFalse(self.sched.req_to_token_pool._m1_cow_no_wait)
        acks = [json.loads(record.getMessage().split("[k31-r1210] ", 1)[1])
                for record in records.records if '"event":"ACK"' in record.getMessage()]
        self.assertEqual([(ack["arm"], ack["m1"]) for ack in acks], [("boot", False)])

    def test_stable_admissions_do_not_drain(self):
        off = self.prepare()
        self.launch(off)
        before = list(self.events)
        self.prepare()
        self.prepare()
        self.assertEqual(self.events, before)

    def test_invalid_mode_and_missing_mode_rejected(self):
        with self.assertRaises(ValueError):
            control.parse_control('{"arm":"x","SGLANG_K31_M1":true}', False, "")
        self.prepare()
        self.path.write_text('{"arm":"missing"}')
        self.assertEqual(self.prepare().arm, "OFF1")

    def test_identical_rewrite_is_read_once(self):
        self.prepare()
        self.write("off", "OFF1")  # same values, a new atomic-file signature
        with patch("builtins.open", wraps=builtins.open) as opened:
            for _ in range(3):
                self.assertEqual(self.prepare().arm, "OFF1")
            self.assertEqual(opened.call_count, 1)

    def test_invalid_document_is_read_once_until_replaced(self):
        self.prepare()
        self.path.write_text("{bad")
        with patch("builtins.open", wraps=builtins.open) as opened:
            for _ in range(3):
                self.assertEqual(self.prepare().arm, "OFF1")
            self.assertEqual(opened.call_count, 1)
        self.assertIsNotNone(self.ctl._error)
        self.write("off", "OFF1")
        with patch("builtins.open", wraps=builtins.open) as opened:
            for _ in range(3):
                self.assertEqual(self.prepare().arm, "OFF1")
            self.assertEqual(opened.call_count, 1)
        self.assertIsNone(self.ctl._error)

    def test_f2_launch_does_not_reread_newer_control(self):
        self.prepare()
        self.write("on", "ON")
        self.sw._read()
        self.assertEqual(self.sw.want, "A")

    def test_pending_load_drain_preserves_indexed_result_verdict(self):
        clock = Clock()
        backend = Backend(clock)
        wrapper, cache, scheduler, _ = verdict_adapter(SRC, backend, FAKE_TORCH)
        batch = queue_batch(wrapper, "old-on")
        batch.k31_r1210 = NS(m1=True)
        backend.results[batch.hicache_consumer_index] = (10, False)
        quiesce = extract_methods(SRC, "mem_cache/unified_cache/unified_cache_linker.py",
                                   "UnifiedCacheLinkerWrapper", ["quiesce_pending_loads"], {})["quiesce_pending_loads"]
        quiesce(wrapper)
        wrapper._finish_at_result = False
        scheduler._finish_external_linker_batch(batch, at_result=False)
        self.assertTrue(wrapper.has_pending_load("old-on"))
        scheduler._finish_external_linker_batch(batch, at_result=True)
        self.assertEqual(backend.finishes, [batch.hicache_consumer_index])
        self.assertFalse(wrapper.has_pending_load("old-on"))
        self.assertTrue(batch.reqs[0].skip_radix_cache_insert)

    def test_cow_forward_snapshot_overrides_later_pool_policy(self):
        pool, clock, counter = make_pool(True)
        pool._m1_cow_no_wait = True
        pool.copy_mamba_state(Ids([1]), Ids([2]), m1=False)
        self.assertTrue(counter.calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
