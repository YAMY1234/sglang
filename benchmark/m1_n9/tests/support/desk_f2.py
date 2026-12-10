#!/usr/bin/env python3
"""Desk tests of F2 (FreeHold + F2Switch) on the real allocator classes.

Run: python3.12 -B desk_f2.py  (from this folder; no torch, no GPU).

What is real: allocator/paged.py, allocator/mamba.py, allocator/base.py, allocator/free_hold.py
and managers/pp_f2_switch.py of the worktree at its HEAD (printed). What is modeled: torch
(fake_torch.py, list-backed), CUDA streams and events (GPU below: a stream is a time at which
its queued work ends; an event fires at the time its stream had reached when it was recorded),
the scheduler (only the attributes the switch binds through, checked against the served code by
TestRealNames) and Atrium's load (its _DeviceIds rule: post after the page-id copy on the
schedule stream and, with the fence, after the forward stream's tail at admission).
The oracle: a load races when a forward launched before its admission touches one of its
destination ids and ends after the load posts.
"""

import ast
import atexit
import io
import logging
import os
import random
import re
import subprocess
import sys
import tempfile
import time as _time
import types
import unittest
from enum import Enum
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
L = os.path.expanduser("~/Documents/Projects/current/kimi31pro-atrium-maxtput")
WT = os.path.expanduser(os.environ.get("M1_SGLANG_SRC", "~/Documents/Projects/sglang-r1210-m1-adapter"))
PY = os.path.join(WT, "python")
SRT = os.path.join(PY, "sglang", "srt")
ATR = os.path.join(L, "cache-policy", "atrium-posters")
ATR_REV = "3e0e47d93cc1"
SERVED = "63be424223"
SPEC = os.path.join(L, "fence2", "notes", "ACK-SPEC-v2.md")
PS = 64
_CTL_ROOT = tempfile.TemporaryDirectory(prefix="m1-adapter-f2-")
atexit.register(_CTL_ROOT.cleanup)

sys.path.insert(0, HERE)
import fake_torch as torch  # noqa: E402


# ---------------------------------------------------------------- GPU model
class GPU:
    def __init__(self):
        self.now = 0.0  # host clock, seconds
        self.current = None


class Stream:
    def __init__(self, gpu, name):
        self.gpu, self.name, self.tail = gpu, name, 0.0
        self.cuda_stream = id(self)

    def enqueue(self, dur):
        start = max(self.tail, self.gpu.now)
        self.tail = start + dur
        return start, self.tail

    def wait_event(self, ev):
        self.tail = max(self.tail, ev.t)


class Event:
    gpu = None

    def __init__(self, *a, **k):
        self.t = None

    def record(self, stream=None):
        s = stream or Event.gpu.current
        self.t = max(s.tail, Event.gpu.now)

    def query(self):
        return Event.gpu.now >= self.t

    def synchronize(self):
        Event.gpu.now = max(Event.gpu.now, self.t)


class FakeTime:
    gpu = None
    base = 0.0

    @staticmethod
    def monotonic():
        return FakeTime.gpu.now

    @staticmethod
    def time():
        return FakeTime.base + FakeTime.gpu.now


# ---------------------------------------------------------------- loading the real files
def _pool_name_from_real_file():
    tree = ast.parse(open(os.path.join(SRT, "mem_cache", "hicache_storage.py")).read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PoolName")
    members = {
        t.id: v.value
        for n in cls.body
        if isinstance(n, ast.Assign)
        for t in n.targets
        for v in [n.value]
        if isinstance(v, ast.Constant)
    }
    return Enum("PoolName", members, type=str)


PoolName = _pool_name_from_real_file()
STAGE = [0]


def _install():
    sys.modules["torch"] = torch
    torch.cuda.Event = Event
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.mem_cache",
        "sglang.srt.mem_cache.allocator",
        "sglang.srt.managers",
    ):
        m = types.ModuleType(name)
        m.__path__ = [os.path.join(PY, *name.split("."))]
        sys.modules[name] = m

    def stub(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m

    stub("sglang.kernels.ops.memory.allocator", alloc_decode_kernel=None, alloc_extend_kernel=None)
    stub(
        "sglang.srt.platforms",
        current_platform=SimpleNamespace(capabilities=SimpleNamespace(supports_triton=False)),
    )
    stub(
        "sglang.srt.utils",
        get_bool_env_var=lambda *a, **k: False,
        get_num_new_pages=None,
        is_hip=lambda: False,
        next_power_of_2=None,
    )
    stub("sglang.srt.mem_cache.hicache_storage", PoolName=PoolName)
    stub("sglang.srt.runtime_context", get_parallel=lambda: SimpleNamespace(pp_rank=STAGE[0]))
    import importlib

    mods = {
        k: importlib.import_module(f"sglang.srt.{k}")
        for k in (
            "mem_cache.allocator.free_hold",
            "mem_cache.allocator.paged",
            "mem_cache.allocator.mamba",
            "managers.pp_f2_switch",
        )
    }
    mods["managers.pp_f2_switch"].time = FakeTime
    return mods


M = _install()
FreeHold = M["mem_cache.allocator.free_hold"].FreeHold
Paged = M["mem_cache.allocator.paged"].PagedTokenToKVPoolAllocator
Slots = M["mem_cache.allocator.mamba"].MambaSlotAllocator
SW = M["managers.pp_f2_switch"]


class Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


# ---------------------------------------------------------------- the harness
class Rig:
    """One PP stage: real allocators, real switch, modeled streams and Atrium loads."""

    def __init__(self, pages=16, slots=4, check=True, fwd_s=0.1, stage=0, ctl=None):
        self.gpu = GPU()
        Event.gpu = FakeTime.gpu = self.gpu
        self.fs = Stream(self.gpu, "forward")
        self.ss = Stream(self.gpu, "schedule")
        self.gpu.current = self.ss
        self.kv = Paged(pages * PS, PS, torch.int64, "cpu", None, True)
        self.sl = Slots(slots, "cpu")
        self.core = SimpleNamespace(fence=self.fs)
        self.wrapper = SimpleNamespace(
            cache_linker=SimpleNamespace(core=self.core), load_observer=None
        )
        self.sched = SimpleNamespace(
            tree_cache=SimpleNamespace(linker=self.wrapper),
            token_to_kv_pool_allocator=self.kv,
            req_to_token_pool=SimpleNamespace(mamba_allocator=self.sl),
            schedule_stream=self.ss,
            forward_ct=0,
        )
        # Not created: before the loop's first write the file is absent.
        self.ctl = os.path.join(tempfile.mkdtemp(prefix="case-", dir=_CTL_ROOT.name), "f2-ctl.txt")
        FakeTime.base = _time.time()
        STAGE[0] = stage
        self.sw = SW.F2Switch(self.ctl, self.sched, check=check)
        self.fwd_s = fwd_s
        self.forwards = []  # [fwd, start, end, touched ids]
        self.loads = []  # (post, fwd admitted after, dest ids, raced)
        self.log = Lines()
        lg = logging.getLogger(SW.__name__)
        lg.handlers[:] = [self.log]
        lg.setLevel(logging.INFO)
        lg.propagate = False

    # host steps
    def write(self, text, read_now=True):
        with open(self.ctl, "w") as f:
            f.write(text + "\n")
        if read_now:
            self.sw._next_read = 0.0

    def launch(self, touched=(), dur=None):
        """_pp_launch_batch: poll, run_batch (forward_ct += 1), the done event, end_launch."""
        fwd = self.sched.forward_ct + 1
        self.sw.begin_launch(fwd)
        self.sched.forward_ct += 1
        self.fs.tail = max(self.fs.tail, self.ss.tail)  # the forward follows the schedule stream
        start, end = self.fs.enqueue(self.fwd_s if dur is None else dur)
        ev = Event()
        ev.record(self.fs)
        self.sw.end_launch(ev, self.sched.forward_ct)
        self.forwards.append([fwd, start, end, set(touched)])
        return fwd

    def advance(self, dt):
        self.gpu.now += dt

    def drain(self):
        self.gpu.now = max(self.gpu.now, self.fs.tail, self.ss.tail) + 1e-6

    # allocations and frees through the real classes
    def alloc_pages(self, n):
        toks = self.kv.alloc(n * PS)
        return None if toks is None else [x // PS for x in toks.tolist()[::PS]]

    def free_pages(self, pages):
        self.kv.free_page_ids(torch.T(list(pages)))

    def alloc_slot(self):
        s = self.sl.alloc(1)
        return None if s is None else s.tolist()[0]

    def free_slot(self, s):
        self.sl.free(torch.T([s]))

    def load(self, n_pages, slot=True):
        """load_back: allocate, observe, then Atrium's _DeviceIds rule decides the post."""
        toks = self.kv.alloc(n_pages * PS)
        assert toks is not None, "load alloc failed"
        st = self.sl.alloc(1) if slot else None
        assert not slot or st is not None, "load slot alloc failed"
        transfers = [SimpleNamespace(name=PoolName.KV, device_indices=toks)]
        if st is not None:
            transfers.append(SimpleNamespace(name=PoolName.MAMBA, device_indices=st))
        if self.wrapper.load_observer is not None:
            self.wrapper.load_observer(transfers)
        post = max(self.ss.tail, self.gpu.now)  # the page-id copy's event
        if self.core.fence is not None:
            post = max(post, self.fs.tail)  # the fence event: behind every launched forward
        dest = {("p", x // PS) for x in toks.tolist()[::PS]}
        if st is not None:
            dest.add(("s", st.tolist()[0]))
        raced = [f[0] for f in self.forwards if f[3] & dest and f[2] > post]
        self.loads.append((post, self.sched.forward_ct + 1, dest, raced, self.core.fence is None))
        return [x for k, x in dest if k == "p"], (st.tolist()[0] if st is not None else None), raced

    # reading the log
    def find(self, kind):
        return [l for l in self.log.lines if l.startswith(f"[k31-f2] {kind} ")]

    def stat(self):
        self.sw._next_stat = 0.0


def fields(line):
    return dict(kv.split("=", 1) for kv in line.split()[2:] if "=" in kv)


# ---------------------------------------------------------------- the tests
class TestHold(unittest.TestCase):
    def test_counts_and_merge(self):
        r = Rig(pages=8)
        r.launch()
        h = r.kv.hold
        h.set(armed=True)
        p = r.alloc_pages(3)
        r.launch({("p", x) for x in p})
        before = r.kv.available_size()
        r.free_pages(p)
        self.assertEqual(h.n, 3)
        self.assertEqual(r.kv.available_size(), before + 3 * PS)
        # 5 left on the free list: asking for 8 takes the young group back, behind a wait
        q = r.alloc_pages(8)
        self.assertEqual(sorted(q), list(range(1, 9)))
        self.assertEqual((h.urgent, h.urgent_wait, h.n), (1, 1, 0))
        self.assertGreaterEqual(r.ss.tail, r.forwards[-1][2])

    def test_aged_group_without_wait(self):
        r = Rig(pages=8)
        r.kv.hold.set(armed=True)
        r.launch()
        p = r.alloc_pages(2)
        r.launch({("p", x) for x in p})
        r.free_pages(p)
        r.launch()
        r.launch()
        r.drain()
        r.sw.begin_launch(r.sched.forward_ct + 1)  # a poll: the watermark passes them
        self.assertIsNone(r.alloc_pages(9))  # 8 pages exist: a refused alloc changes nothing
        self.assertEqual(r.kv.hold.urgent_wait, 0)

    def test_building_group_gets_its_launch(self):
        h = FreeHold()
        h.set(armed=True)
        h.end_launch("e1", 1)
        h.begin_launch(2)
        self.assertTrue(h.put((torch.T([5]),)))
        self.assertEqual(h.groups[0][:2], [2, None])
        self.assertEqual(h.take(10), [])  # no event yet: not returnable
        h.end_launch("e2", 2)
        self.assertEqual(h.groups[0][:2], [2, "e2"])

    def test_unarmed_and_before_any_launch(self):
        h = FreeHold()
        self.assertFalse(h.put((torch.T([1]),)))
        h.set(armed=True)
        self.assertFalse(h.put((torch.T([1]),)))  # nothing launched: nothing in flight

    def test_mamba_hold_copies_the_view(self):
        r = Rig(slots=4)
        r.sl.hold.set(armed=True)
        r.launch()
        row = torch.T([3])
        r.sl.free(row)
        row.d[0] = 99  # the caller rewrites its row
        self.assertEqual(r.sl.hold.groups[0][2][0].tolist(), [3])

    def test_determinism_across_stages(self):
        """P3: the same host calls with different forward lengths hand out the same ids."""
        out = []
        for fwd_s in (0.05, 0.4):
            rnd = random.Random(7)
            r = Rig(pages=32, slots=8, fwd_s=fwd_s)
            r.write("B t1")
            r.launch()
            owned, got = [], []
            for _ in range(200):
                r.advance(rnd.choice((0.0, 0.02, 0.1)))
                if owned and rnd.random() < 0.5:
                    pg, s = owned.pop(rnd.randrange(len(owned)))
                    r.free_pages(pg)
                    r.free_slot(s)
                n = rnd.randint(1, 4)
                if r.kv.available_size() >= n * PS and r.sl.available_size() >= 1:
                    pg = r.alloc_pages(n)
                    s = r.alloc_slot()
                    got.append((tuple(pg), s))
                    owned.append((pg, s))
                r.launch({("p", x) for pg, _ in owned for x in pg})
            out.append((got, r.kv.hold.urgent_wait))
        self.assertEqual(out[0][0], out[1][0])
        self.assertNotEqual(out[0][1], out[1][1])  # the timing did differ where it could


class TestSwitch(unittest.TestCase):
    def test_engine_guarantee_tracks_barrier_and_fence(self):
        r = Rig()
        r.launch()
        linker = r.wrapper.cache_linker
        self.assertFalse(linker.engine_load_fence_free_safe)
        r.write("B engine-fact")
        r.launch()
        self.assertEqual(r.sw.state, "ARMING")
        self.assertFalse(linker.engine_load_fence_free_safe)
        r.drain()
        r.launch()
        self.assertEqual(r.sw.state, "B")
        self.assertTrue(linker.engine_load_fence_free_safe)
        self.assertIsNone(r.core.fence)
        r.write("A engine-fact-off")
        r.launch()
        self.assertFalse(linker.engine_load_fence_free_safe)
        self.assertIsNotNone(r.core.fence)

    def spec_shapes(self):
        with open(SPEC) as f:
            return dict(self.shape(l) for l in f.read().splitlines() if l.startswith("[k31-f2"))

    def shape(self, line):
        w = line.split()
        if w[0] == "[k31-f2-stat]":
            return w[0], [kv.split("=")[0] for kv in w[1:]]
        key = " ".join(w[:2]) + (" " + w[2] if w[1] in ("ACK", "STEP") else "")
        return key, [kv.split("=")[0] for kv in w[2:] if "=" in kv]

    def test_order_and_lines(self):
        """P4: the reader's order, every field as ACK-SPEC-v2, the VOID rule silent."""
        r = Rig()
        r.launch()
        self.assertEqual(len(r.find("BOUND")), 1)
        r.write("B s1")
        f1 = r.launch()  # the hold goes on at this poll; forward f1-1 still runs
        self.assertEqual(r.sw.state, "ARMING")
        self.assertIsNotNone(r.core.fence)
        r.launch()
        self.assertEqual(r.sw.state, "ARMING")  # forward f1-1 has not ended yet
        r.advance(0.15)
        f3 = r.launch()
        self.assertEqual(r.sw.state, "B")
        self.assertIsNone(r.core.fence)
        ack = fields(r.find("ACK")[-1])
        self.assertEqual(int(ack["hold_on_fwd"]), f1)
        self.assertEqual(int(ack["barrier_fwd"]), f1 - 1)
        self.assertEqual(int(ack["fence_off_fwd"]), f3 + 1)
        self.assertEqual(ack["barrier_done"], "1")
        self.assertGreater(int(ack["fence_off_fwd"]), int(ack["hold_on_fwd"]))
        r.write("A s2")
        g1 = r.launch()
        self.assertEqual(r.sw.state, "DISARMING")
        self.assertIsNotNone(r.core.fence)
        self.assertTrue(r.kv.hold.armed)
        r.drain()
        g2 = r.launch()
        self.assertEqual(r.sw.state, "A")
        ack = fields(r.find("ACK")[-1])
        self.assertEqual(int(ack["fence_on_fwd"]), g1 + 1)
        self.assertEqual(int(ack["barrier_fwd"]), g1)
        self.assertEqual(int(ack["hold_off_fwd"]), g2)
        self.assertGreaterEqual(int(ack["hold_off_fwd"]), int(ack["fence_on_fwd"]))
        self.assertEqual((ack["held"], ack["reason"], ack["tag"]), ("0/0", "ctl", "s2"))
        # forms against the frozen spec
        r.write("C s3")
        r.launch()
        r.stat()
        r.launch()
        spec = self.spec_shapes()
        seen = set()
        for l in r.log.lines:
            if l.startswith("[k31-f2"):
                key, names = self.shape(l)
                self.assertIn(key, spec, l)
                self.assertEqual(names, spec[key], l)
                seen.add(key)
        for k in ("[k31-f2] BOUND", "[k31-f2] STEP S=ARMING", "[k31-f2] STEP S=DISARMING",
                  "[k31-f2] ACK S=B", "[k31-f2] ACK S=A", "[k31-f2] BADCTL", "[k31-f2-stat]"):
            self.assertIn(k, seen)

    def test_same_text_ignored_and_round_trips(self):
        r = Rig()
        r.launch()
        for i in range(6):
            r.write(("B" if i % 2 == 0 else "A") + f" t{i}")
            r.launch()
            r.drain()
            r.launch()
            r.launch()
        self.assertEqual(r.sw.state, "A")
        self.assertEqual(len(r.find("ACK")), 6)
        r.write("A t5")  # the text it last read: ignored
        r.launch()
        r.drain()
        r.launch()
        self.assertEqual(len(r.find("ACK")), 6)
        r.write("B t6")
        r.launch()
        r.drain()
        r.launch()
        self.assertEqual((r.sw.state, len(r.find("ACK"))), ("B", 7))

    def test_refused(self):
        r = Rig()
        r.core.fence = None  # booted with the fence off
        r.launch()
        self.assertEqual(len(r.find("REFUSED")), 1)
        self.assertIn("why=fence_at_boot=False", r.find("REFUSED")[0])
        r.write("B x")
        r.launch()
        self.assertEqual(r.sw.state, "A")
        self.assertIsNone(r.kv.hold.watch)


class TestPlants(unittest.TestCase):
    def p1(self, arm):
        """P1: a request yields while its forward runs; its page and slot go to a new load."""
        r = Rig(pages=4, slots=1)
        r.launch()
        if arm in ("hold", "nohold"):
            r.write("B p1")
            r.launch()
            r.drain()
            r.launch()
            self.assertEqual(r.sw.state, "B")
        if arm == "nohold":  # the planted violation: B without the safe-free
            for h in (r.kv.hold, r.sl.hold):
                h.set(armed=False)
        pg = r.alloc_pages(4)
        s = r.alloc_slot()
        r.launch({("p", x) for x in pg} | {("s", s)}, dur=0.5)
        r.advance(0.01)
        r.free_pages(pg)  # the yield (#6): released while its forward runs
        r.free_slot(s)
        dest, slot, raced = r.load(4)
        self.assertEqual(set(dest), set(pg))
        self.assertEqual(slot, s)
        r.drain()
        r.launch()
        return r, raced

    def test_p1_planted_violation_fires(self):
        r, raced = self.p1("nohold")
        self.assertTrue(raced, "the oracle must see the read land while the forward runs")
        self.assertEqual(r.sw.uaf, 1)
        u = fields(r.find("UNSAFE")[0])
        self.assertEqual((u["S"], u["kind"]), ("B", "page"))
        self.assertGreater(int(u["freed_fwd"]), max(int(u["passed_fwd"]), int(u["waited_fwd"])))
        self.assertEqual(len(r.find("LATCH")), 1)
        self.assertIsNotNone(r.core.fence)
        r.drain()
        r.launch()
        self.assertEqual(r.sw.state, "A")
        self.assertIn("reason=uaf", r.find("ACK")[-1])
        r.write("B again")
        r.launch()
        self.assertEqual(r.sw.state, "A")
        self.assertIn("why=latched", r.find("REFUSED")[-1])

    def test_p1_with_hold_passes(self):
        r, raced = self.p1("hold")
        self.assertEqual(raced, [])
        self.assertEqual((r.sw.uaf, r.sw.prot, r.sw.dprot), (0, 1, 0))
        self.assertEqual(r.find("UNSAFE"), [])
        self.assertEqual(r.kv.hold.urgent_wait, 1)

    def b_rig(self):
        r = Rig(pages=4, slots=1)
        r.launch()
        r.write("B d")
        r.launch()
        r.drain()
        r.launch()
        self.assertEqual(r.sw.state, "B")
        r.drain()
        return r

    def phase_exposure(self, r):
        """(prot + dprot) between the ACK S=B and the ACK S=A that ends the phase (ACK-SPEC-v2)."""
        r.write("A d-end")
        r.launch()
        r.drain()
        r.launch()
        acks = [fields(l) for l in r.find("ACK")]
        b = next(a for a in acks if a["S"] == "B")
        a = [a for a in acks if a["S"] == "A"][-1]
        return int(a["prot"]) + int(a["dprot"]) - int(b["prot"]) - int(b["dprot"])

    def test_dprot_delay_only_reads_exposed(self):
        """S7 plant: freed while its forward runs, handed to a fence-free load only after that
        forward ended (no stream wait): prot 0, dprot 1, the phase reads exposed."""
        r = self.b_rig()
        pg, s = r.alloc_pages(4), r.alloc_slot()
        r.launch({("p", x) for x in pg} | {("s", s)}, dur=0.5)
        r.advance(0.01)
        r.free_pages(pg)
        r.free_slot(s)
        r.drain()  # the forward ends before the load takes the ids back
        dest, slot, raced = r.load(4)
        self.assertEqual((set(dest), slot, raced), (set(pg), s, []))
        r.drain()
        r.launch()
        r.drain()
        r.launch()
        self.assertEqual((r.sw.uaf, r.sw.prot, r.sw.dprot), (0, 0, 1))
        self.assertEqual(r.kv.hold.urgent_wait + r.sl.hold.urgent_wait, 0)
        self.assertEqual(self.phase_exposure(r), 1)

    def test_dprot_no_free_during_forward_reads_no_read(self):
        """S7 plant: every free comes after the forwards ended: prot + dprot = 0, SAFETY NO READ."""
        r = self.b_rig()
        pg, s = r.alloc_pages(4), r.alloc_slot()
        r.launch({("p", x) for x in pg} | {("s", s)}, dur=0.5)
        r.drain()  # the forward ended before the free
        r.free_pages(pg)
        r.free_slot(s)
        dest, slot, raced = r.load(4)
        self.assertEqual((set(dest), slot, raced), (set(pg), s, []))
        r.drain()
        r.launch()
        r.drain()
        r.launch()
        self.assertEqual((r.sw.uaf, r.sw.prot, r.sw.dprot), (0, 0, 0))
        self.assertEqual(self.phase_exposure(r), 0)

    def test_p1_fenced_counts_exp(self):
        r, raced = self.p1("A")
        self.assertEqual(raced, [])
        self.assertEqual((r.sw.uaf, r.sw.prot, r.sw.exp), (0, 0, 1))

    def test_p4_early_fence_off_fires(self):
        """P4: fence off before the barrier forward ended (the step the order forbids)."""
        r = Rig(pages=4, slots=1)
        r.launch()
        pg = r.alloc_pages(4)
        s = r.alloc_slot()
        r.launch({("p", x) for x in pg} | {("s", s)}, dur=0.5)
        r.advance(0.01)
        r.free_pages(pg)  # freed in A: no hold
        r.free_slot(s)
        r.write("B p4")
        r.launch()
        self.assertEqual(r.sw.state, "ARMING")
        r.core.fence = None  # planted: skip the barrier
        dest, slot, raced = r.load(4)
        self.assertTrue(raced)
        r.drain()
        r.launch()
        self.assertEqual(r.sw.uaf, 1)  # the detector reads the fence itself, not the state
        self.assertEqual(len(r.find("UNSAFE")), 1)
        self.assertIsNotNone(r.core.fence)  # the latch put it back
        self.assertEqual(r.sw.state, "A")

    def run_mix(self, seed, hold=True, n=400):
        """P2: random yields, finishes and loads over many forwards with A/B switches."""
        rnd = random.Random(seed)
        r = Rig(pages=48, slots=12, fwd_s=0.12)
        r.launch()
        live = []  # [pages, slot, last fwd]
        texts = 0
        for i in range(n):
            if i % 60 == 5:
                texts += 1
                r.write(("B" if texts % 2 else "A") + f" m{texts}")
            if not hold:
                for h in (r.kv.hold, r.sl.hold):
                    h.set(armed=False)
            # results come back: finished requests free after their forward ended
            for q in list(live):
                f = next(x for x in r.forwards if x[0] == q[2])
                if f[2] <= r.gpu.now and rnd.random() < 0.3:
                    live.remove(q)
                    r.free_pages(q[0])
                    r.free_slot(q[1])
            # yields / aborts: free while the forward may still run
            if live and rnd.random() < 0.25:
                q = live.pop(rnd.randrange(len(live)))
                r.free_pages(q[0])
                r.free_slot(q[1])
            # admissions, some with a load
            for _ in range(rnd.randint(0, 2)):
                k = rnd.randint(1, 4)
                if r.kv.available_size() < k * PS or r.sl.available_size() < 1:
                    break
                if rnd.random() < 0.6:
                    pg, s, _ = r.load(k)
                else:
                    pg, s = r.alloc_pages(k), r.alloc_slot()
                live.append([pg, s, r.sched.forward_ct + 1])
            fwd = r.launch({("p", x) for q in live for x in q[0]} | {("s", q[1]) for q in live})
            for q in live:
                q[2] = fwd
            r.advance(rnd.choice((0.0, 0.03, 0.08, 0.2)))
        r.drain()
        r.launch()
        r.launch()
        return r

    def test_p2_unplanted_reads_zero(self):
        for seed in range(6):
            r = self.run_mix(seed)
            races = [l for l in r.loads if l[3]]
            self.assertEqual(races, [], f"seed {seed}")
            self.assertEqual(r.sw.uaf, 0, f"seed {seed}")
            self.assertGreater(len(r.find("ACK")), 4)
            self.assertGreater(r.sw.prot + r.sw.exp, 0, f"seed {seed}: no exposure at all")

    def test_p2_without_hold_every_race_is_flagged(self):
        """No false negative: every fence-free load that races has its UNSAFE line."""
        raced = flagged = extra = 0
        for seed in range(12):
            r = self.run_mix(seed, hold=False)
            unsafe = [fields(l) for l in r.find("UNSAFE")]
            posts = {int(u["post_fwd"]) for u in unsafe}
            for post, post_fwd, dest, races, free in r.loads:
                if races and free:
                    raced += 1
                    self.assertIn(post_fwd, posts, f"seed {seed}: missed a race at {post_fwd}")
            racing_posts = {l[1] for l in r.loads if l[3] and l[4]}
            flagged += len(unsafe)
            extra += len(posts - racing_posts)
        print(f"\n  hold off, 12 seeds: {raced} racing fence-free loads, {flagged} UNSAFE lines, "
              f"{extra} UNSAFE forwards with no racing load (the detector's over-approximation)")
        self.assertGreater(raced, 0)


class TestRealNames(unittest.TestCase):
    """COMMON (23): the names the switch and the stubs use exist in the served code."""

    def show(self, repo, rev, path):
        return subprocess.run(
            ["git", "-C", repo, "show", f"{rev}:{path}"], capture_output=True, text=True, check=True
        ).stdout

    def test_atrium_fence_attribute(self):
        src = self.show(ATR, ATR_REV, "atrium/adapters/sglang/linker.py")
        tree = ast.parse(src)
        stores, loads = [], []
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and n.attr == "fence":
                (stores if isinstance(n.ctx, ast.Store) else loads).append(n.lineno)
        print(f"\n  Atrium {ATR_REV} linker.py .fence stores {sorted(stores)} loads {sorted(loads)}")
        self.assertEqual(sorted(stores), [341])
        self.assertEqual(sorted(loads), [572, 573])
        psrc = self.show(ATR, ATR_REV, "atrium/adapters/sglang/prefill.py")
        pst = [
            n.lineno
            for n in ast.walk(ast.parse(psrc))
            if isinstance(n, ast.Attribute) and n.attr == "fence" and isinstance(n.ctx, ast.Store)
        ]
        print(f"  Atrium prefill.py .fence stores {pst}")
        self.assertEqual(pst, [])
        self.assertRegex(src, r"\n            self\.core = core\n")  # AtriumLinker.core

    def test_sglang_names_at_served(self):
        s = lambda p: self.show(os.path.expanduser("~/Documents/Projects/sglang"), SERVED, "python/sglang/srt/" + p)
        sched = s("managers/scheduler.py")
        for pat in (r"self\.schedule_stream = ", r"self\.forward_ct = 0", r"self\.tree_cache = ",
                    r"self\.token_to_kv_pool_allocator = ", r"self\.req_to_token_pool = ",
                    r"self\.forward_ct \+= 1"):
            self.assertRegex(sched, pat)
        self.assertRegex(s("mem_cache/unified_radix_cache.py"), r"self\.linker = UnifiedCacheLinkerWrapper\(")
        self.assertRegex(s("mem_cache/unified_cache/unified_cache_linker.py"), r"self\.cache_linker = cache_linker")
        self.assertRegex(s("mem_cache/memory_pool.py"), r"self\.mamba_allocator = MambaSlotAllocator\(")
        hs = s("mem_cache/hicache_storage.py")
        self.assertRegex(hs, r"\n    device_indices: Optional\[torch\.Tensor\] = None")
        self.assertRegex(hs, r"\n    name: PoolName\n")
        mixin = s("managers/scheduler_pp_mixin.py")
        self.assertRegex(
            mixin,
            r"result = self\.run_batch\(cur_batch, pp_proxy_tensors\)[\s\S]{0,1200}"
            r"event = self\.device_module\.Event\(\)\n\s+event\.record\(self\.device_module\.current_stream\(\)\)",
        )
        self.assertEqual(mixin.count("self.run_batch("), 1)
        rc = s("runtime_context.py")
        self.assertIn('"pp_rank"', rc)

    def test_fake_torch_covers_the_new_code(self):
        used = set()
        for rel in ("mem_cache/allocator/free_hold.py", "managers/pp_f2_switch.py", "mem_cache/allocator/mamba.py"):
            for n in ast.walk(ast.parse(open(os.path.join(SRT, rel)).read())):
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "torch":
                    used.add(n.attr)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute) and getattr(n.value.value, "id", "") == "torch":
                    used.add(f"{n.value.attr}.{n.attr}")
        missing = [u for u in sorted(used) if not _has(torch, u)]
        print(f"\n  torch names used by the new code: {sorted(used)}")
        self.assertEqual(missing, [])


def _has(mod, dotted):
    obj = mod
    for part in dotted.split("."):
        if not hasattr(obj, part):
            return False
        obj = getattr(obj, part)
    return True


class TestCost(unittest.TestCase):
    def test_host_cost_python_path(self):
        """The Python path of the hold and the detector per call (fake torch: no CUDA API time)."""
        r = Rig(pages=4096, slots=256)
        r.launch()
        r.write("B c")
        r.launch()
        r.drain()
        r.launch()
        reps = 900
        pg = [r.alloc_pages(4) for _ in range(reps)]
        t0 = _time.perf_counter()
        for p in pg:
            r.free_pages(p)
        t_free = (_time.perf_counter() - t0) / reps
        r.drain()
        t0 = _time.perf_counter()
        r.sw.begin_launch(r.sched.forward_ct + 1)
        t_check = (_time.perf_counter() - t0) / reps
        r.sw.end_launch(Event(), r.sched.forward_ct + 1)
        r.sched.forward_ct += 1
        r2 = Rig(pages=4096, slots=256, check=False)
        r2.launch()
        r2.write("B c")
        r2.launch()
        r2.drain()
        r2.launch()
        pg = [r2.alloc_pages(4) for _ in range(reps)]
        t0 = _time.perf_counter()
        for p in pg:
            r2.free_pages(p)
        t_free0 = (_time.perf_counter() - t0) / reps
        print(f"\n  per free of 4 pages, armed: hold only {t_free0*1e6:.1f} us, with check {t_free*1e6:.1f} us;"
              f" check work in the poll per free record {t_check*1e6:.1f} us (desk CPU, Python path only)")


if __name__ == "__main__":
    head = subprocess.run(["git", "-C", WT, "rev-parse", "--short=10", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", WT, "status", "--porcelain", "--", "python"], capture_output=True, text=True).stdout.strip()
    print(f"build {head} dirty={'yes' if dirty else 'no'}; python {sys.version.split()[0]}")
    unittest.main(verbosity=2)
