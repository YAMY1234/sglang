"""PP stage decoupling (SGLANG_PP_DECOUPLE_HOST): bounded send windows and the
per-epoch state digest that checks every stage holds the same scheduler state.

Decoupled stages reach a micro-batch epoch at different wall times, but each one
must apply the same allocator and radix tree operations in the same epoch order;
the digest, compared per epoch, is how a run proves that.
"""

import random
import threading
import time
import unittest
import weakref
from array import array
from collections import defaultdict, deque
from contextlib import nullcontext
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch  # noqa: E402

from sglang.srt.distributed import parallel_state  # noqa: E402
from sglang.srt.managers import pp_decouple  # noqa: E402
from sglang.srt.managers.pp_decouple import PPSendWindow, PPSendWindows  # noqa: E402
from sglang.srt.managers.schedule_batch import (  # noqa: E402
    Req,
    ReqKvInfo,
    ScheduleBatch,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin  # noqa: E402
from sglang.srt.runtime_context import get_parallel  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator  # noqa: E402
from sglang.srt.mem_cache.base_prefix_cache import (  # noqa: E402
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams  # noqa: E402
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool  # noqa: E402
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _Payload:
    is_cpu = False


class _FakeWork:
    def __init__(self, name, log):
        self.name = name
        self.log = log

    def wait(self):
        self.log.append(self.name)


class _FakeP2PWork:
    """P2PWork shape: the work handle and the tensor it keeps alive."""

    def __init__(self, name, log):
        self.work = _FakeWork(name, log)
        self.payload = _Payload()


def _round(name, log, n=2):
    return [_FakeP2PWork(f"{name}.{i}", log) for i in range(n)]


class TestPPSendWindow(CustomTestCase):
    def test_waits_only_rounds_beyond_bound_oldest_first_and_releases_them(self):
        log = []
        window = PPSendWindow(bound=2)
        rounds = [_round(f"r{i}", log) for i in range(4)]
        payloads = [weakref.ref(work.payload) for r in rounds for work in r]
        for r in rounds[:2]:
            self.assertEqual(window.push(works=r), 0)
        self.assertEqual(log, [])
        self.assertEqual(window.push(works=rounds[2]), 1)
        self.assertEqual(window.push(works=rounds[3]), 1)
        self.assertEqual(log, ["r0.0", "r0.1", "r1.0", "r1.1"])
        # Callers clear their work list after handing it over (_pp_commit_comm_work).
        for r in rounds:
            r.clear()
        self.assertEqual([ref() is None for ref in payloads], [True] * 4 + [False] * 4)
        # Empty rounds (ranks that sent nothing) do not occupy the window.
        self.assertEqual(window.push(works=[]), 0)
        self.assertEqual(window.drain(), 2)
        self.assertEqual(log[4:], ["r2.0", "r2.1", "r3.0", "r3.1"])
        self.assertTrue(all(ref() is None for ref in payloads))

    def test_peak_counts_outstanding_rounds_and_restarts_at_the_current_depth(self):
        log = []
        windows = PPSendWindows.create(bound=3, tensor_bound=1)
        for i in range(3):
            windows.req.push(works=_round(f"q{i}", log))
            windows.proxy.push(works=_round(f"p{i}", log))
        self.assertEqual(
            windows.take_peaks(),
            {"req": 3, "proxy": 2, "output": 0, "transfer": 0, "release": 0},
        )
        self.assertEqual(windows.take_peaks()["req"], 3)
        windows.req.drain()
        self.assertEqual(windows.take_peaks()["req"], 3)
        self.assertEqual(windows.take_peaks()["req"], 0)

    def test_inbox_counts_pops_that_found_their_message_received(self):
        items = iter(range(3))
        gate = threading.Event()

        def recv_one():
            gate.wait()
            return next(items)

        inbox = pp_decouple.PPRecvInbox(recv_one=recv_one, depth=2, name="t-inbox")
        gate.set()
        deadline = time.monotonic() + 10
        while inbox._queue.qsize() < 2 and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertEqual((inbox.pop(), inbox.pop(), inbox.pop()), (0, 1, 2))
        pops, ready = inbox.take_counts()
        self.assertEqual(pops, 3)
        self.assertGreaterEqual(ready, 2)
        self.assertEqual(inbox.take_counts(), (0, 0))

    def test_commit_windows_sends_but_waits_a_cuda_graph_fenced_proxy_now(self):
        log = []
        scheduler = SchedulerPPMixin()
        scheduler.pp_comm_stream_ctx = nullcontext()
        scheduler.scheduler_stage_metrics = None
        scheduler.pp_send_windows = PPSendWindows.create(bound=1)
        recorded = []
        scheduler._pp_record_comm_event = lambda: recorded.append("event") or "event"

        work = _round("req0", log)
        scheduler._pp_commit_comm_work(work, window=scheduler.pp_send_windows.req)
        self.assertEqual((log, work, len(scheduler.pp_send_windows.req)), ([], [], 1))

        scheduler.send_proxy_work = _round("proxy0", log)
        scheduler.send_proxy_requires_forward_fence = False
        scheduler._pp_commit_proxy_send_work()
        self.assertEqual(log, [])
        # A CUDA-graph proxy aliases replay buffers: the next forward is fenced on it.
        scheduler.send_proxy_work = _round("proxy1", log)
        scheduler.send_proxy_requires_forward_fence = True
        scheduler._pp_commit_proxy_send_work()
        self.assertEqual(log, ["proxy1.0", "proxy1.1"])
        self.assertEqual(scheduler.pp_send_done_event, "event")
        self.assertEqual(len(scheduler.pp_send_windows.proxy), 1)


class _CountedWork:
    """A gloo send Work: is_completed() turns true only once it is waited."""

    def __init__(self):
        self.waits = 0

    def wait(self):
        self.waits += 1

    def is_completed(self):
        return self.waits > 0


class TestPPLateRecv(CustomTestCase):
    def _scheduler(self, late, log):
        scheduler = SchedulerPPMixin()
        scheduler.pp_comm_stream_ctx = nullcontext()
        scheduler._pp_tensor_dict_inbox = defaultdict(deque)
        scheduler._pp_late_recv = late
        scheduler.launch_event = "fwd-end"
        scheduler.pp_comm_stream = SimpleNamespace(
            wait_event=lambda event: log.append(("wait", event))
        )
        scheduler.pp_group = SimpleNamespace(
            recv_tensor_dict=lambda **kw: log.append(("recv",)) or {"__msg_type__": "proxy"}
        )
        scheduler._pp_record_comm_event = lambda: None
        return scheduler

    def test_late_receive_is_posted_behind_the_previous_forward(self):
        """A receive kernel posted during a forward spins there until its sender sends and
        blocks the forward's cooperative kernels; late receive orders it after that forward."""
        log = []
        self._scheduler(True, log)._pp_recv_typed_dict(expected_kind="proxy")
        self.assertEqual(log, [("wait", "fwd-end"), ("recv",)])
        log.clear()
        self._scheduler(False, log)._pp_recv_typed_dict(expected_kind="proxy")
        self.assertEqual(log, [("recv",)])


class _DoneEvent:
    """A CUDA event: query() turns true once synchronize() ran or it was made done."""

    def __init__(self, name, log, done=False):
        self.name, self.log, self.done = name, log, done

    def query(self):
        return self.done

    def synchronize(self):
        self.log.append(self.name)
        self.done = True


class TestPPHostLead(CustomTestCase):
    def _scheduler(self, bound, events):
        scheduler = SchedulerPPMixin()
        scheduler._pp_host_lead_max = bound
        scheduler._pp_launch_events = deque(events)
        return scheduler

    def test_next_batch_waits_until_fewer_than_the_bound_are_not_handed_on(self):
        """A stage builds its next batch only once fewer than SGLANG_PP_HOST_LEAD_MAX of its forwards
        are not handed on, waiting oldest first and never on one already handed on."""
        log = []
        names = [("done", True), ("a", False), ("b", False), ("c", False)]
        events = [_DoneEvent(name, log, done) for name, done in names]
        scheduler = self._scheduler(2, events)
        scheduler._pp_bound_host_lead()
        self.assertEqual(log, ["a", "b"])
        self.assertEqual([e.name for e in scheduler._pp_launch_events], ["c"])
        scheduler._pp_bound_host_lead()
        self.assertEqual(log, ["a", "b"])

    def test_handoff_is_the_push_into_the_next_ring_else_the_forward_end(self):
        """Through the copy-engine ring a forward is handed on when its push lands, which waits for
        the next stage to free the slot; any other way, when the forward ends."""
        from sglang.srt.managers import pp_ce_push

        scheduler = SchedulerPPMixin()
        scheduler.launch_event = "fwd-end"
        push = pp_ce_push.PushWork(SimpleNamespace(event="push-done"), [])
        scheduler.send_proxy_work = [_FakeP2PWork("meta", []), push]
        self.assertEqual(scheduler._pp_handoff_event(), "push-done")
        scheduler.send_proxy_work = [_FakeP2PWork("nccl", [])]
        self.assertEqual(scheduler._pp_handoff_event(), "fwd-end")


class TestPPCEPush(CustomTestCase):
    def test_layout_is_aligned_and_the_slot_reuse_waits_for_the_previous_user(self):
        from sglang.srt.managers.pp_ce_push import CESlice, free_target, pack_layout, slot_of

        layout, used = pack_layout(
            [("hidden_states", torch.bfloat16, (3, 5), 30), ("residual", torch.bfloat16, (3, 5), 30)]
        )
        self.assertEqual(
            [(k, v.offset) for k, v in layout], [("hidden_states", 0), ("residual", 256)]
        )
        self.assertEqual(used, 512)
        self.assertIsInstance(layout[0][1], CESlice)
        # Two slots: seq 2 reuses slot 0 and waits until seq 0 was released (released value = seq + 1).
        self.assertEqual((slot_of(2, 2), free_target(2, 2)), (0, 1))
        self.assertLessEqual(free_target(1, 2), 0)

    def test_a_message_must_fit_the_next_stages_slot_and_a_fallback_is_counted(self):
        """Stages may size their input rings differently (the proxy grows with depth): a push is
        checked against the next stage's slot, and messages that go over NCCL are counted."""
        from sglang.srt.managers.pp_ce_push import PPCEPush

        ce = PPCEPush.__new__(PPCEPush)
        ce.slot_bytes, ce.peer_slot_bytes, ce.fallbacks, ce.max_bytes, ce._timed = 128, 512, 0, 0, []
        ce.log_interval = 0
        self.assertTrue(ce.fits({"hidden_states": torch.zeros(64, dtype=torch.uint8), "tag": "b"}))
        big = {k: torch.zeros(300, dtype=torch.uint8) for k in ("hidden_states", "attn_res_bank")}
        self.assertFalse(ce.fits(big))
        self.assertEqual(ce.take_stats(), {"fallbacks": 1, "max_mib": 1})
        self.assertEqual(ce.take_stats(), {"fallbacks": 0, "max_mib": 0})

    def test_the_interval_line_counts_messages_and_fallbacks_since_boot(self):
        """SGLANG_PP_CE_PUSH_LOG_INTERVAL: take_stats() (the bubble diag) does not reset the since-boot totals."""
        from sglang.srt.managers.pp_ce_push import PPCEPush

        ce = PPCEPush.__new__(PPCEPush)
        ce.slot_bytes, ce.peer_slot_bytes, ce.fallbacks, ce.max_bytes, ce._timed = 128, 2 << 20, 0, 0, []
        ce.rank, ce.log_interval, ce.totals, ce.log_extra = 3, 60.0, [0, 0, 0], None
        logger = "sglang.srt.managers.pp_ce_push"
        ce._next_log = 0
        with self.assertLogs(logger, "INFO") as logs:
            ce.fits({"hidden_states": torch.zeros(64, dtype=torch.uint8)})
        self.assertEqual(len(logs.output), 1)
        self.assertIn("PP CE push on PP3: 1 messages, fallbacks=0 since boot, largest 1 MiB", logs.output[0])
        ce.fits({"hidden_states": torch.zeros(3 << 20, dtype=torch.uint8)})  # before the next line is due
        ce.take_stats()
        ce._next_log = 0
        ce.log_extra = lambda: {"min_free_mib": 4739}
        with self.assertLogs(logger, "INFO") as logs:
            ce.fits({"hidden_states": torch.zeros(64, dtype=torch.uint8)})
        self.assertIn("PP CE push on PP3: 3 messages, fallbacks=1 since boot, largest 3 MiB", logs.output[0])
        self.assertTrue(logs.output[0].endswith('{"min_free_mib": 4739}'), logs.output[0])

    def test_checksum_sums_the_int32_view_of_each_tensor_and_writes_once(self):
        """Debug copy check: each side sums every pushed tensor's int32 view (bytes when not a multiple of 4) for the
        first N messages, then writes them once; sender and receiver files must match message by message."""
        import json
        import tempfile

        from sglang.srt.managers.pp_ce_push import _CEChecksum

        with tempfile.TemporaryDirectory() as d:
            ck = _CEChecksum(2, f"{d}/ck.json", "cpu")
            h = torch.arange(6, dtype=torch.bfloat16).reshape(3, 2)
            odd = torch.arange(3, dtype=torch.uint8)
            ck.add([("hidden_states", h), ("tag", odd)])
            ck.add([("hidden_states", h + 1)])
            ck.add([("hidden_states", h + 2)])  # past N: ignored
            got = json.load(open(f"{d}/ck.json"))
        self.assertEqual(got["keys"], [["hidden_states", "tag"], ["hidden_states"]])
        self.assertEqual(got["sums"][0][:2], [int(h.view(torch.int32).sum()), 3])
        self.assertEqual(got["sums"][1][0], int((h + 1).view(torch.int32).sum()))

    def _gated_ce(self, log, gated, has_prev=False):
        import queue as _queue

        from sglang.srt.managers.pp_ce_push import PPCEPush

        ce = PPCEPush.__new__(PPCEPush)
        ce.rank, ce.device_id, ce.slots, ce.send_seq, ce.gated, ce.has_prev = 0, 0, 2, 0, gated, has_prev
        ce.ring_va = ce.ring_bytes = 0
        ce.stream = "push"
        ce._gate_q, ce._gate_lock, ce._gate_pending, ce._gate_thread = _queue.SimpleQueue(), threading.Lock(), 0, None
        slot_free = defaultdict(threading.Event)

        def gate_wait(slot, target, ready):
            if target > 0:
                slot_free[target + ce.slots - 1].wait()

        ce._gate_wait = gate_wait
        ce._enqueue_push = lambda seq, slot, layout, tensors, ready: log.append(("push", seq)) or f"done{seq}"
        ce.release = lambda stream, slot_seq: log.append(("release", slot_seq))
        return ce, slot_free

    def test_a_gated_push_enqueues_its_copies_only_once_its_slot_is_free(self):
        """SGLANG_PP_CE_PUSH_GATED: copies parked behind a stream wait would stall every other peer copy from the
        GPU, so a push whose slot is still in use is held back; later pushes keep their order through the gate."""
        from unittest.mock import patch

        log = []
        ce, slot_free = self._gated_ce(log, gated=True)
        t = {"hidden_states": torch.zeros(4)}
        with patch("torch.cuda.set_device"):
            _, w0 = ce.push(t, None)
            _, w1 = ce.push(t, None)
            _, w2 = ce.push(t, None)  # reuses slot 0: waits until seq 0 was released
            ce.gated = False
            _, w3 = ce.push(t, None)  # gate turned off, but work is still queued at it
            self.assertTrue(w1.work.event.enqueued.wait(5))
            time.sleep(0.2)
            self.assertEqual(log, [("push", 0), ("push", 1)])
            self.assertFalse(w2.work.event.enqueued.is_set())
            slot_free[2].set()
            slot_free[3].set()
            self.assertTrue(w3.work.event.enqueued.wait(5))
        self.assertEqual(log, [("push", 0), ("push", 1), ("push", 2), ("push", 3)])
        self.assertEqual(w2.work.event.done, "done2")
        deadline = time.time() + 5
        while ce._gate_pending and time.time() < deadline:
            time.sleep(0.01)
        ce.push(t, None)
        self.assertEqual(log[-1], ("push", 4))  # nothing at the gate any more: enqueued at once

    def test_gate_every_stage_gates_a_middle_stage_and_releases_in_order(self):
        """SGLANG_PP_CE_PUSH_GATED=2: a stage with an input ring gates its push too; its release is a flag store
        on the given stream after the copy out of the slot, and a release on another stream than the last one
        first waits for that stream, so a slot's flag only grows."""
        from unittest.mock import patch

        log = []
        ce, slot_free = self._gated_ce(log, gated=2, has_prev=True)
        ce.release = type(ce).release.__get__(ce)
        ce._release_after = ce._release_stream = None
        stores = []
        ce._peer_free_view = [SimpleNamespace(fill_=lambda v, i=i: stores.append((i, v))) for i in range(2)]

        class _Stream:
            def __init__(self, name):
                self.name = name

            def wait_stream(self, other):
                log.append(("wait_stream", self.name, other.name))

            def wait_event(self, e):
                log.append(("wait_event", self.name, e))

        fwd, other = _Stream("forward"), _Stream("other")
        t = {"hidden_states": torch.zeros(4)}
        with patch("torch.cuda.set_device"), patch("torch.cuda.stream", lambda s: nullcontext()):
            _, w0 = ce.push(t, None)
            _, w1 = ce.push(t, None)
            _, w2 = ce.push(t, None)  # gated: waits for slot 0
            self.assertTrue(w1.work.event.enqueued.wait(5))
            time.sleep(0.2)
            self.assertEqual(log, [("push", 0), ("push", 1)])
            ce._release_after = "copied-out"
            ce.release(fwd, (1, 4))
            ce.release(fwd, (0, 5))
            ce.release(other, (1, 6))
            slot_free[2].set()
            self.assertTrue(w2.work.event.enqueued.wait(5))
        self.assertEqual(stores, [(1, 5), (0, 6), (1, 7)])
        self.assertEqual(
            log,
            [("push", 0), ("push", 1), ("wait_event", "forward", "copied-out"), ("wait_stream", "other", "forward"), ("push", 2)],
        )

    def test_an_ungated_push_enqueues_at_once(self):
        for gated, has_prev in ((False, False), (True, True)):
            # A stage with an input ring never gates: its forward's work parked on the next input would hold back
            # the copies and the input-slot release the gate thread enqueues later, while that input waits for them.
            log = []
            ce, _ = self._gated_ce(log, gated=gated, has_prev=has_prev)
            for seq in range(3):
                _, w = ce.push({"hidden_states": torch.zeros(4)}, None)
                ce.release("push", (seq % 2, seq))
            self.assertEqual(log, [x for seq in range(3) for x in (("push", seq), ("release", (seq % 2, seq)))])
            self.assertEqual(w.work.event, "done2")
            self.assertIsNone(ce._gate_thread)

    def _scheduler(self, last, log, gated=0):
        from sglang.srt.managers.pp_ce_push import CEWait

        scheduler = SchedulerPPMixin()
        scheduler.pp_comm_stream_ctx = nullcontext()
        scheduler.forward_stream = "forward"
        scheduler.pp_send_done_event = None
        scheduler.schedule_stream = "schedule"
        scheduler.forward_stream = SimpleNamespace(
            name="forward",
            wait_stream=lambda s: None,
            wait_event=lambda e: log.append(("fwd_wait_event", e)),
        )
        scheduler.pp_group = SimpleNamespace(is_last_rank=last)
        scheduler._pp_record_comm_event = lambda: "comm-tail"
        ce = SimpleNamespace(
            stream=SimpleNamespace(name="push", wait_event=lambda e: log.append(("push_wait", e))),
            wait_full=lambda stream, ss: log.append(("wait_full", stream.name, ss)),
            release=lambda stream, ss: log.append(("release", stream.name, ss)),
            gated=gated,
        )
        scheduler._pp_ce = ce
        scheduler.pp_proxy_recv_event = CEWait((1, 7))
        return scheduler

    def test_forward_waits_on_the_slot_and_releases_it_after_its_own_push(self):
        """The slot may be read in place by the stage's outgoing send (an in-place residual): a
        non-last stage releases it on the push stream after that push, an NCCL fallback after the
        fallback send's work; the last stage releases it on the forward stream."""
        log = []
        s = self._scheduler(False, log)
        s._pp_wait_forward_dependencies()
        self.assertEqual(log, [("wait_full", "forward", (1, 7))])
        s._pp_ce_release_input()
        self.assertEqual(log[1:], [("release", "push", (1, 7))])
        s._pp_ce_release_input()
        self.assertEqual(len(log), 2)

        log.clear()
        s = self._scheduler(False, log)
        s._pp_wait_forward_dependencies()
        sent = _round("nccl", log)
        s._pp_ce_release_input(nccl_send_work=sent)
        self.assertEqual(
            log[1:], ["nccl.0", "nccl.1", ("push_wait", "comm-tail"), ("release", "push", (1, 7))]
        )

        log.clear()
        s = self._scheduler(True, log)
        s._pp_wait_forward_dependencies()
        s._pp_ce_release_input()
        self.assertEqual(log[1:], [("release", "forward", (1, 7))])

    def test_gate_every_stage_releases_on_the_forward_stream(self):
        """SGLANG_PP_CE_PUSH_GATED=2: the push is enqueued later by the gate thread, so a non-last stage releases
        its input slot in program order on the forward stream (the push copied in-slot tensors out first); an
        NCCL fallback send still fences it."""
        log = []
        s = self._scheduler(False, log, gated=2)
        s._pp_wait_forward_dependencies()
        s._pp_ce_release_input()
        self.assertEqual(log[1:], [("release", "forward", (1, 7))])

        log.clear()
        s = self._scheduler(False, log, gated=2)
        s._pp_wait_forward_dependencies()
        s._pp_ce_release_input(nccl_send_work=_round("nccl", log))
        self.assertEqual(
            log[1:], ["nccl.0", "nccl.1", ("fwd_wait_event", "comm-tail"), ("release", "forward", (1, 7))]
        )

    def test_a_fallback_send_after_a_pushed_input_waits_each_gloo_send_once(self):
        """A stage whose input came by push and whose output does not fit a slot sends it over
        NCCL, with the metadata over gloo. The release fences only the NCCL send; the gloo sends
        stay in the send window, which waits them once (a second wait never returns)."""
        log = []
        s = self._scheduler(False, log)
        s._pp_wait_forward_dependencies()
        host = [_CountedWork() for _ in range(2)]
        sent = [parallel_state.P2PWork(w, torch.zeros(1)) for w in host] + _round("nccl", log, n=1)
        s._pp_ce_release_input(nccl_send_work=sent)
        self.assertEqual(
            log[1:], ["nccl.0", ("push_wait", "comm-tail"), ("release", "push", (1, 7))]
        )
        window = PPSendWindow(0)
        window.push(sent)
        self.assertEqual([w.waits for w in host], [1, 1])


class TestPPDebugFileFastInherit(CustomTestCase):
    def test_a_fifth_field_switches_the_fast_bank_inherit(self):
        import tempfile

        from sglang.srt.environ import envs

        with tempfile.NamedTemporaryFile("w", suffix=".lead", delete=False) as f:
            f.write("0 2 1 0 1")
        s = SchedulerPPMixin()
        s._pp_ce = None
        s._pp_host_lead_file, s._pp_host_lead_read_at, s._pp_host_lead_max = f.name, 0.0, 0
        s._pp_launch_events, s._pp_early_send_when_ready = deque(), True
        with envs.SGLANG_ATTN_RES_FAST_INHERIT.override(False):
            s._pp_reread_host_lead_max()
            self.assertTrue(envs.SGLANG_ATTN_RES_FAST_INHERIT.get())


class TestPPLaunchCredit(CustomTestCase):
    def _ce(self, reads):
        from sglang.srt.managers.pp_ce_push import PPCEPush

        ce = PPCEPush.__new__(PPCEPush)
        ce.credit_seen, ce.reads, it = 0, [], iter(reads)
        ce._credit_read = lambda: ce.reads.append(next(it)) or ce.reads[-1]
        return ce

    def test_the_first_stage_waits_while_k_launched_have_not_finished_on_the_last(self):
        """SGLANG_PP_LAUNCH_CREDIT: the first stage builds its next micro-batch only once fewer than K of those it
        launched are unfinished on the last stage; it reads the word only when the count it last saw leaves no
        credit, and runs other host work between reads."""
        from unittest.mock import patch

        ce = self._ce([3, 5, 6, 9])
        between = []
        with patch("time.sleep"):
            self.assertTrue(ce.credit_wait(launched=10, k=5, between=lambda: between.append(1)))
            self.assertEqual((ce.reads, len(between), ce.credit_seen), ([3, 5, 6], 2, 6))
            self.assertFalse(ce.credit_wait(launched=10, k=5))
            self.assertEqual(ce.reads, [3, 5, 6])
            self.assertFalse(ce.credit_wait(launched=11, k=5))
            self.assertEqual(ce.reads, [3, 5, 6, 9])

    def test_the_last_stage_stores_its_forward_count_in_stream_order(self):
        from unittest.mock import patch

        from sglang.srt.managers.pp_ce_push import PPCEPush

        ce = PPCEPush.__new__(PPCEPush)
        stores, cur = [], []

        class _On:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                cur.append(self.stream)

            def __exit__(self, *exc):
                cur.pop()

        ce._credit_view = SimpleNamespace(fill_=lambda v: stores.append((cur[-1], v)))
        with patch("torch.cuda.stream", _On):
            ce.credit_return("forward", 1)
            ce.credit_return("forward", 2)
        self.assertEqual(stores, [("forward", 1), ("forward", 2)])

    def test_setup_hands_the_first_stage_word_to_the_last_stage_only(self):
        from unittest.mock import patch

        from sglang.srt.managers import pp_ce_push

        sent, attached = [], []
        word = {"credit": ("fabric", 4)}

        def group(rank):
            return SimpleNamespace(
                rank_in_group=rank,
                world_size=4,
                cpu_group=None,
                send_object=lambda obj, dst, async_send, tag: sent.append((rank, dst, obj, tag)) or [],
                recv_object=lambda src, tag: dict(word) if src == 0 else None,
            )

        ce = SimpleNamespace(attach_credit=lambda got, first_rank: attached.append((got, first_rank)))
        with patch("sglang.srt.utils.cuda_vmm_utils.all_ranks_ok", lambda group, ok: ok):
            for rank in range(4):
                self.assertTrue(pp_ce_push._exchange_credit(ce, pp_group=group(rank), tag=7, exports=dict(word)))
        self.assertEqual(sent, [(0, 3, word, 7)])
        self.assertEqual(attached, [(word, 0)])

    def _scheduler(self, first, last, bound, credit_k=None):
        log = []
        scheduler = SchedulerPPMixin()
        scheduler.pp_group = SimpleNamespace(is_first_rank=first, is_last_rank=last)
        scheduler.forward_stream = "forward"
        scheduler._pp_ce = SimpleNamespace(
            credit_k=bound if credit_k is None else credit_k,
            credit_seen=0,
            gated=2,
            credit_wait=lambda launched, k, between: log.append(("wait", launched, k, between)),
            credit_return=lambda stream, count: log.append(("return", stream, count)),
        )
        scheduler._pp_launch_credit = bound
        return scheduler, log

    def test_the_first_stage_counts_launches_and_waits_only_without_credit(self):
        s, log = self._scheduler(first=True, last=False, bound=2)
        s._pp_pd_flush_early_sends = "flush-early-sends"
        s._pp_wait_launch_credit(early_send=True)
        s._pp_count_launch_credit()
        s._pp_count_launch_credit()
        s._pp_wait_launch_credit(early_send=True)
        s._pp_wait_launch_credit(early_send=False)
        self.assertEqual(log, [("wait", 2, 2, "flush-early-sends"), ("wait", 2, 2, None)])

    def test_the_last_stage_returns_one_credit_per_forward_on_the_forward_stream(self):
        s, log = self._scheduler(first=False, last=True, bound=9)
        s._pp_count_launch_credit()
        s._pp_count_launch_credit()
        self.assertEqual(log, [("return", "forward", 1), ("return", "forward", 2)])
        for first, last, credit_k in ((False, False, 9), (True, False, 0), (False, True, 0)):
            s, log = self._scheduler(first=first, last=last, bound=0, credit_k=credit_k)
            s._pp_count_launch_credit()
            self.assertEqual((log, s._pp_credit_count), ([], 0))

    def test_the_debug_file_switches_the_bound_only_with_the_word_set_up(self):
        """A fourth field of SGLANG_DEBUG_PP_HOST_LEAD_MAX_FILE sets the bound (-1: pp_size + 1); counting goes on
        while it is 0, so switching it on later starts from aligned counts."""
        import tempfile
        from unittest.mock import patch

        from sglang.srt.managers import scheduler_pp_mixin

        with tempfile.NamedTemporaryFile("w", suffix=".lead", delete=False) as f:
            f.write("0 2 1 -1")
        for credit_k, want in ((9, 9), (0, 0)):
            s, _ = self._scheduler(first=True, last=False, bound=0, credit_k=credit_k)
            s._pp_host_lead_file, s._pp_host_lead_read_at, s._pp_host_lead_max = f.name, 0.0, 0
            s._pp_launch_events, s._pp_early_send_when_ready = deque(), True
            with patch.object(scheduler_pp_mixin, "get_parallel", lambda: SimpleNamespace(pp_size=8)):
                s._pp_reread_host_lead_max()
            self.assertEqual(s._pp_launch_credit, want)


class _StageModel:
    """One PP stage's allocator and radix tree, driven by per-epoch operations."""

    def __init__(self, page_count=512):
        self.allocator = TokenToKVPoolAllocator(
            size=page_count,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        self.req_pool = ReqToTokenPool(
            size=8, max_context_len=64, device="cpu", enable_memory_saver=False
        )
        self.cache = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=self.req_pool,
                token_to_kv_pool_allocator=self.allocator,
                page_size=1,
            )
        )
        self.locked = {}

    def apply(self, op):
        kind, rid, arg = op
        if kind == "admit":
            key = RadixKey(array("q", arg))
            kv = self.allocator.alloc(len(arg))
            matched = self.cache.insert(InsertParams(key=key, value=kv)).prefix_len
            self.allocator.free(kv[:matched])
            node = self.cache.match_prefix(MatchPrefixParams(key=key)).last_device_node
            self.cache.inc_lock_ref(node)
            self.locked[rid] = node
        elif kind == "release":
            self.cache.dec_lock_ref(self.locked.pop(rid))
        else:
            self.cache.evict(EvictParams(num_tokens=arg))

    def digest(self):
        sizes, tensors = pp_decouple.collect_pp_state(
            token_to_kv_pool_allocator=self.allocator,
            req_to_token_pool=self.req_pool,
            tree_cache=self.cache,
        )
        return pp_decouple.pp_state_digest(sizes=sizes, tensors=tensors)


def _epoch_script(num_epochs, seed=7):
    """Admissions share a few system prompts (node splits), releases retire the
    oldest locked request, evictions free unlocked leaves."""
    rng = random.Random(seed)
    prompts = [[1000 * p + i for i in range(6)] for p in range(3)]
    active, script = deque(), []
    for epoch in range(num_epochs):
        ops = []
        for _ in range(rng.randint(0, 2)):
            rid = f"e{epoch}r{len(ops)}"
            suffix = [10 * len(script) + i for i in range(rng.randint(2, 6))]
            ops.append(("admit", rid, rng.choice(prompts) + suffix))
            active.append(rid)
        if active and rng.random() < 0.6:
            ops.append(("release", active.popleft(), None))
        if rng.random() < 0.3:
            ops.append(("evict", None, rng.randint(1, 12)))
        script.append(ops)
    return script


def _run_stages(script, num_stages, every, late_release_stage=None, seed=11):
    """Advance stages through the epochs in a random interleaving; each logs a
    digest line every `every` epochs, so log order is not epoch order."""
    rng = random.Random(seed)
    stages = [_StageModel() for _ in range(num_stages)]
    next_epoch = [0] * num_stages
    carried = [[] for _ in range(num_stages)]
    log = []
    while min(next_epoch) < len(script):
        rank = rng.choice([r for r in range(num_stages) if next_epoch[r] < len(script)])
        epoch = next_epoch[rank]
        ops = carried[rank] + [op for op in script[epoch] if op[0] != "release"]
        releases = [op for op in script[epoch] if op[0] == "release"]
        if rank == late_release_stage:
            # Models applying a relayed event when it arrives, not at its epoch.
            carried[rank] = releases
        else:
            ops = ops + releases
            carried[rank] = []
        for op in ops:
            stages[rank].apply(op)
        next_epoch[rank] = epoch + 1
        if (epoch + 1) % every == 0:
            record = pp_decouple.PPStateDigest(
                pp_rank=rank, dp_rank=0, epoch=epoch + 1, digest=stages[rank].digest()
            )
            log.append("INFO scheduler " + pp_decouple.format_digest_line(record))
    return log


class TestPPStateDigest(CustomTestCase):
    NUM_STAGES = 4
    NUM_EPOCHS = 48
    EVERY = 4

    def test_stages_agree_at_equal_epochs_whatever_their_interleaving(self):
        script = _epoch_script(self.NUM_EPOCHS)
        log = _run_stages(script, self.NUM_STAGES, self.EVERY)
        records = pp_decouple.parse_digest_lines(log)
        self.assertEqual(len(records), self.NUM_STAGES * self.NUM_EPOCHS // self.EVERY)
        # The interleaving must actually skew stages, or grouping is untested.
        self.assertNotEqual(
            [r.epoch for r in records], sorted(r.epoch for r in records)
        )
        report = pp_decouple.find_digest_mismatches(records, pp_size=self.NUM_STAGES)
        self.assertEqual((report.mismatched, report.incomplete), ({}, []))
        self.assertGreater(len({r.digest for r in records}), 1)

    def test_an_event_applied_off_epoch_is_flagged_at_exactly_those_epochs(self):
        script = _epoch_script(self.NUM_EPOCHS)
        log = _run_stages(script, self.NUM_STAGES, self.EVERY, late_release_stage=2)
        report = pp_decouple.find_digest_mismatches(
            pp_decouple.parse_digest_lines(log), pp_size=self.NUM_STAGES
        )
        expected = {
            (epoch, 0)
            for epoch in range(self.EVERY, self.NUM_EPOCHS + 1, self.EVERY)
            if any(op[0] == "release" for op in script[epoch - 1])
        }
        self.assertTrue(expected)
        self.assertEqual(set(report.mismatched), expected)
        for stages in report.mismatched.values():
            others = {digest for rank, digest in stages.items() if rank != 2}
            self.assertEqual(len(others), 1)
            self.assertNotIn(stages[2], others)

    def test_free_list_order_is_part_of_the_state(self):
        first, second = _StageModel(), _StageModel()
        for stage, order in ((first, (0, 1)), (second, (1, 0))):
            kv = [stage.allocator.alloc(4), stage.allocator.alloc(4)]
            for i in order:
                stage.allocator.free(kv[i])
        # Same free set, different order: the next allocation would diverge.
        self.assertEqual(
            first.allocator.available_size(), second.allocator.available_size()
        )
        self.assertNotEqual(first.digest(), second.digest())

    def test_a_cut_short_log_is_incomplete_not_mismatched(self):
        records = [
            pp_decouple.PPStateDigest(pp_rank=r, dp_rank=0, epoch=e, digest="d")
            for e in (4, 8)
            for r in range(self.NUM_STAGES)
            if not (e == 8 and r == 3)
        ]
        report = pp_decouple.find_digest_mismatches(records, pp_size=self.NUM_STAGES)
        self.assertEqual((report.mismatched, report.incomplete), ({}, [(8, 0)]))


def _batch(*rows):
    """rows: (rid, prefix_len, extend_len)."""
    return SimpleNamespace(
        reqs=[SimpleNamespace(rid=rid) for rid, _, _ in rows],
        prefix_lens=[prefix for _, prefix, _ in rows],
        extend_lens=[extend for _, _, extend in rows],
    )


def _record(rank, epoch, **parts):
    return pp_decouple.PPStateDigest(
        pp_rank=rank,
        dp_rank=0,
        epoch=epoch,
        digest=pp_decouple.combine_parts(parts, ("batches", "slots")),
        parts=parts,
    )


class TestPPRankInvariantDigest(CustomTestCase):
    def test_batch_log_matches_only_for_the_same_batches_in_build_order(self):
        logs = [pp_decouple.PPBatchLog() for _ in range(3)]
        first, second = _batch(("r0", 0, 16), ("r1", 4096, 512)), _batch(("r2", 0, 8))
        for log in logs[:2]:
            for batch in (first, None, second):
                log.add(batch)
        # Same request, split at another prefix length.
        for batch in (first, None, _batch(("r2", 4, 4))):
            logs[2].add(batch)
        self.assertEqual(logs[0].hexdigest(), logs[1].hexdigest())
        self.assertNotEqual(logs[0].hexdigest(), logs[2].hexdigest())

    def test_slot_map_ignores_collection_order_duplicates_and_slotless_requests(self):
        reqs = [SimpleNamespace(rid=f"r{i}", kv=ReqKvInfo(req_pool_idx=i)) for i in range(4)]
        waiting = SimpleNamespace(rid="w", kv=ReqKvInfo())
        self.assertEqual(
            pp_decouple.slot_map_digest(reqs),
            pp_decouple.slot_map_digest(reqs[::-1] + reqs[:2] + [waiting]),
        )
        swapped = [
            SimpleNamespace(rid=r.rid, kv=ReqKvInfo(req_pool_idx=3 - i)) for i, r in enumerate(reqs)
        ]
        self.assertNotEqual(
            pp_decouple.slot_map_digest(reqs), pp_decouple.slot_map_digest(swapped)
        )

    def test_digest_reads_fields_that_real_req_and_schedule_batch_have(self):
        """The digest ran only against stand-ins and crashed at its first epoch on the
        server (Req keeps its pool row under kv); exercise it on the real classes."""
        reqs = [
            Req(f"r{i}", "", array("q", [1, 2, 3]), SamplingParams()) for i in range(2)
        ]
        reqs[0].kv.req_pool_idx = 5
        batch = ScheduleBatch(reqs=reqs, batch_is_full=False)
        batch.prefix_lens, batch.extend_lens = [0, 64], [3, 3]
        log = pp_decouple.PPBatchLog()
        log.add(batch)
        self.assertEqual(
            pp_decouple.slot_map_digest(reqs),
            pp_decouple.slot_map_digest([reqs[0]]),
        )
        self.assertEqual(len(log.hexdigest()), 16)

    def test_a_proxy_from_another_micro_batch_stops_the_stage(self):
        """A stage that ran its forward on another batch's activations would corrupt KV silently when
        the token counts happen to match; the batch identity in the proxy makes it fail loudly."""
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

        def batch(rids, tokens):
            b = ScheduleBatch(
                reqs=[Req(r, "", array("q", [1, 2]), SamplingParams()) for r in rids],
                batch_is_full=False,
            )
            b.extend_num_tokens = tokens
            return b

        scheduler = SchedulerPPMixin()
        scheduler.forward_ct = 3
        a, b = batch(["r1", "r2"], 16384), batch(["r3", "r4"], 16384)
        proxy = PPProxyTensors({"hidden_states": None, pp_decouple.PROXY_BATCH_KEY: pp_decouple.proxy_batch_tag(a)})
        scheduler._pp_assert_proxy_batch(proxy, a)
        self.assertNotIn(pp_decouple.PROXY_BATCH_KEY, proxy.tensors)
        proxy.tensors[pp_decouple.PROXY_BATCH_KEY] = pp_decouple.proxy_batch_tag(a)
        with get_parallel().override(pp_rank=4), self.assertRaisesRegex(
            RuntimeError, "arrived for batch"
        ):
            scheduler._pp_assert_proxy_batch(proxy, b)

    def test_an_informational_part_does_not_make_stages_mismatch(self):
        records = [
            _record(
                rank, epoch, batches="b", slots="s", device=f"d{rank * (epoch > 4)}"
            )
            for epoch in (4, 8)
            for rank in range(4)
        ] + [
            _record(rank, 12, batches=f"b{rank == 3}", slots="s", device=f"d{rank}")
            for rank in range(4)
        ]
        report = pp_decouple.find_digest_mismatches(records, pp_size=4)
        self.assertEqual(set(report.mismatched), {(12, 0)})
        self.assertEqual(
            pp_decouple.first_part_mismatches(records),
            {("device", 0): 8, ("batches", 0): 12},
        )

    def test_scheduler_logs_the_invariant_parts_of_its_live_requests(self):
        stage = _StageModel()
        stage.apply(("admit", "r0", [1, 2, 3, 4]))
        running = SimpleNamespace(
            rid="r1", kv=ReqKvInfo(req_pool_idx=stage.req_pool.alloc_rows(1)[0])
        )
        inflight = SimpleNamespace(
            rid="r2", kv=ReqKvInfo(req_pool_idx=stage.req_pool.alloc_rows(1)[0])
        )
        scheduler = SimpleNamespace(
            token_to_kv_pool_allocator=stage.allocator,
            req_to_token_pool=stage.req_pool,
            tree_cache=stage.cache,
            mbs=[None, SimpleNamespace(reqs=[running])],
            running_mbs=[SimpleNamespace(reqs=[running]), SimpleNamespace(reqs=[])],
            disagg_prefill_inflight_queue=[inflight],
            chunked_req=None,
        )
        batch_log = pp_decouple.PPBatchLog()
        batch_log.add(_batch(("r1", 0, 4)))
        with (
            get_parallel().override(pp_rank=0, attn_dp_rank=0),
            self.assertLogs(
                "sglang.srt.managers.scheduler_pp_mixin", level="INFO"
            ) as logs,
        ):
            SchedulerPPMixin._pp_log_state_digest(scheduler, 256, batch_log)
        (record,) = pp_decouple.parse_digest_lines(logs.output)
        self.assertEqual(
            (record.epoch, sorted(record.parts)), (256, ["batches", "device", "slots"])
        )
        self.assertEqual(
            record.parts["slots"], pp_decouple.slot_map_digest([running, inflight])
        )
        self.assertEqual(
            record.digest, pp_decouple.combine_parts(record.parts, ("batches", "slots"))
        )

    def test_records_without_parts_still_parse(self):
        line = pp_decouple.DIGEST_LOG_PREFIX + (
            '{"pp_rank":1,"dp_rank":0,"epoch":256,"digest":"abc"}'
        )
        (record,) = pp_decouple.parse_digest_lines([line])
        self.assertEqual((record.digest, record.parts), ("abc", {}))


class TestHiCacheLoadRing(CustomTestCase):
    """The layer-wise load-back event ring holds one slot per micro-batch a PP stage can have in flight
    (pp_size + pp_async_batch_depth, plus one), at least the 3 of the overlap scheduler; the env overrides."""

    def test_ring_size_is_derived_from_the_pp_depth(self):
        from sglang.srt.managers.cache_controller import layer_load_ring_size

        self.assertEqual(layer_load_ring_size(pp_size=1, pp_async_batch_depth=0, override=0), 3)
        self.assertEqual(layer_load_ring_size(pp_size=2, pp_async_batch_depth=0, override=0), 3)
        self.assertEqual(layer_load_ring_size(pp_size=8, pp_async_batch_depth=0, override=0), 9)
        self.assertEqual(layer_load_ring_size(pp_size=8, pp_async_batch_depth=2, override=0), 11)
        self.assertEqual(layer_load_ring_size(pp_size=8, pp_async_batch_depth=0, override=4), 4)

    @unittest.skipUnless(torch.cuda.is_available(), "LayerLoadingEvent holds CUDA events")
    def test_producer_wraps_over_the_ring(self):
        from sglang.srt.managers.cache_controller import LayerDoneCounter

        self.assertEqual(LayerDoneCounter(num_layers=2).num_counters, 3)
        counter = LayerDoneCounter(num_layers=2, num_counters=9)
        self.assertEqual(len(counter.events), 9)
        self.assertEqual([counter.update_producer() for _ in range(10)], list(range(9)) + [0])


class _FillCounter:
    def __init__(self, num_layers):
        self.num_layers = num_layers
        self.consumer_index = 0
        self.waits = []

    def wait_until(self, layer):
        self.waits.append(layer)


class _FillMambaPool:
    def __init__(self):
        self.cleared = []

    def clear_slots(self, indices):
        self.cleared.append(indices.tolist())


class _FillKVPool:
    def __init__(self, tokens, page_size, counter):
        self.kv_buffer = [torch.randn(tokens + page_size, 1, 8) for _ in range(2)]
        self.index_k_with_scale_buffer = [torch.randint(1, 255, (tokens // page_size + 1, 12), dtype=torch.uint8)]
        self.layer_transfer_counter = counter

    def get_contiguous_buf_infos(self):
        return [b.data_ptr() for b in self.kv_buffer], None, None

    def get_state_buf_infos(self):
        return [b.data_ptr() for b in self.index_k_with_scale_buffer], None, None


class _FillReqPool:
    def __init__(self, counter):
        self.mamba_pool = _FillMambaPool()
        self.layer_transfer_counter = counter
        self.flushed = 0

    def flush_pending_cow(self):
        self.flushed += 1

    def get_mamba_indices(self, req_pool_indices):
        return req_pool_indices + 100

    def translate_mamba_indices(self, slots):
        return slots

    def translate_mamba_write_indices(self, slots):
        return slots


class _FillRunner:
    def __init__(self, log, last, hidden=6):
        from sglang.srt.model_executor.model_runner import ModelRunnerOutput

        self._out = ModelRunnerOutput
        self.log, self.last, self.hidden, self.page_size = log, last, hidden, 4
        self.kv_index_translator = SimpleNamespace(is_translating=False)
        self.hisparse_coordinator = None
        self.model_config = SimpleNamespace(vocab_size=11)
        self.dtype = torch.float32
        self.model = self
        counter = _FillCounter(3)
        self.token_to_kv_pool = _FillKVPool(64, self.page_size, counter)
        self.req_to_token_pool = _FillReqPool(counter)

    def get_warmup_fill_output_specs(self, dtype, capture_hidden_mode):
        if self.last:
            return {"next_token_logits": (("B", 11), dtype), "hidden_states": (("T", 2 * self.hidden), dtype)}
        return {"hidden_states": (("T", self.hidden), dtype), "residual": ((3, "T", self.hidden), dtype)}

    def _maybe_execute_deferred_mamba_cow_and_clear(self, fb):
        self.log.append("mamba_cow")

    def _forward_raw(self, fb, pp_proxy_tensors, *args, **kwargs):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

        self.log.append("model_forward")
        self.req_to_token_pool.mamba_pool.cleared.append("forward")
        t, bs = fb.input_ids.shape[0], fb.batch_size
        if self.last:
            ret = LogitsProcessorOutput(next_token_logits=torch.randn(bs, 11), hidden_states=torch.randn(t, 2 * self.hidden))
        else:
            ret = PPProxyTensors({"hidden_states": torch.randn(t, self.hidden), "residual": torch.randn(3, t, self.hidden)})
        return self._out(logits_output=ret, can_run_graph=False)


class _FillGen:
    pass


class _FillSched:
    """run_batch stands in for the scheduler work around the forward: allocation, radix insert, KV send."""

    def __init__(self, first, last, log):
        from sglang.srt.disaggregation.utils import DisaggregationMode
        from sglang.utils import TypeBasedDispatcher

        self.log = log
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.pp_group = SimpleNamespace(is_first_rank=first, is_last_rank=last, rank_in_group=0 if first else 1)
        self.tp_worker = SimpleNamespace(model_runner=_FillRunner(log, last))
        self.queued = []
        self._request_dispatcher = TypeBasedDispatcher([(_FillGen, self.queued.append)])
        self.sent = []

    def _poll_timeout_aborts(self):
        return []

    def run_batch(self, batch, pp_proxy_tensors=None):
        self.log.append("alloc")
        out = self.tp_worker.model_runner._forward_raw(batch.fb, pp_proxy_tensors)
        self.log.extend(["radix_insert", "kv_transfer"])
        self.sent.append(batch.fb.out_cache_loc.tolist())
        if self.pp_group.is_last_rank:
            ids = out.logits_output.next_token_logits.argmax(-1)
            return SimpleNamespace(next_token_ids=ids, pp_hidden_states_proxy_tensors=None)
        return SimpleNamespace(pp_hidden_states_proxy_tensors=out.logits_output)


def _fill_batch(tokens, bs, max_new_tokens=1, start=0):
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode

    fb = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        input_ids=torch.zeros(tokens, dtype=torch.int64),
        batch_size=bs,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        mm_input_embeds=None,
        out_cache_loc=torch.arange(start, start + tokens, dtype=torch.int64),
        req_pool_indices=torch.arange(bs, dtype=torch.int64),
        mamba_track_indices=torch.arange(bs, dtype=torch.int64) + 200,
        mamba_track_mask=torch.tensor([True] + [False] * (bs - 1)),
    )
    reqs = [SimpleNamespace(sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens)) for _ in range(bs)]
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, return_logprob=False, reqs=reqs, extend_num_tokens=tokens, fb=fb
    )


def _fill_k3_model(rank, hidden=7168, vocab=163840):
    """Run K3's actual boot declaration without importing/constructing GPU layers.

    Only the declaration methods and their integer ceil-div helper are extracted;
    the shapes below are model config, not copied implementations of the methods.
    """
    import ast
    from pathlib import Path

    import sglang

    path = Path(sglang.__file__).parent / "srt/models/kimi_k3.py"
    tree = ast.parse(path.read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_cdiv":
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in (
            "KimiK3LinearForCausalLM", "KimiK3ForConditionalGeneration"
        ):
            node.bases = []
            node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "get_warmup_fill_output_specs"]
            nodes.append(node)
    # These are TP1 metadata fixtures; no distributed process group is created.
    namespace = {"torch": torch, "get_parallel": lambda: SimpleNamespace(tp_size=1)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    model = namespace["KimiK3LinearForCausalLM"]()
    model.config = SimpleNamespace(hidden_size=hidden, vocab_size=vocab, attn_res_block_size=12)
    model.model = SimpleNamespace(
        attn_bank=object(), end_layer=min(12 * (rank + 1), 93),
        # Synthetic taps include stage boundaries and the final layer.
        dspark_layers_to_capture=[11, 23, 47, 59, 83, 92],
    )
    model.pp_group = SimpleNamespace(is_last_rank=rank == 7)
    model.capture_aux_hidden_states = True
    model.logits_processor = SimpleNamespace(keep_last_hidden_states=False)
    wrapper = namespace["KimiK3ForConditionalGeneration"]()
    wrapper.language_model = model
    return wrapper


class TestWarmupFill(CustomTestCase):
    def _fill(self, first=True, last=False, off_file="", arm_file="", max_reqs=0, token=7, before_install=None):
        from sglang.srt.managers.warmup_fill import WarmupFill

        log = []
        sched = _FillSched(first, last, log)
        if before_install is not None:
            before_install(sched)
        fill = WarmupFill(sched, off_file=off_file, token=token, arm_file=arm_file, max_reqs=max_reqs)
        fill.install()
        return sched, fill, log

    def _learn(self, sched):
        # An optional real prelude; templates are already ready at install.
        sched.run_batch(_fill_batch(10, 2, max_new_tokens=4))
        sched.run_batch(_fill_batch(14, 4, max_new_tokens=4))

    def test_skip_runs_the_same_scheduler_calls_as_normal_without_the_model_forward(self):
        sched, fill, log = self._fill()
        self._learn(sched)
        log.clear()
        sched.run_batch(_fill_batch(16, 2, max_new_tokens=4))
        normal = list(log)
        log.clear()
        result = sched.run_batch(_fill_batch(16, 2))
        self.assertEqual(normal, ["alloc", "model_forward", "radix_insert", "kv_transfer"])
        self.assertEqual(log, ["alloc", "mamba_cow", "radix_insert", "kv_transfer"])
        self.assertEqual(sched.sent[-1], sched.sent[-2])
        tensors = result.pp_hidden_states_proxy_tensors.tensors
        self.assertEqual(tensors.pop("__warmup_fill__"), 1)
        self.assertEqual(tuple(tensors["hidden_states"].shape), (16, 6))
        self.assertEqual(tuple(tensors["residual"].shape), (3, 16, 6))
        self.assertTrue(all(bool((t == 0).all()) for t in tensors.values()))
        self.assertEqual((fill.skipped_batches, fill.skipped_tokens), (1, 16))
        # Every layer wait the forward would make, once per distinct counter, and the pending COW flushed.
        self.assertEqual(sched.tp_worker.model_runner.token_to_kv_pool.layer_transfer_counter.waits[-3:], [0, 1, 2])
        self.assertEqual(sched.tp_worker.model_runner.req_to_token_pool.flushed, 1)

    def test_skip_zero_fills_new_kv_rows_index_pages_and_state_slots_only(self):
        sched, fill, _ = self._fill()
        self._learn(sched)
        runner = sched.tp_worker.model_runner
        kv = runner.token_to_kv_pool
        before = [b.clone() for b in kv.kv_buffer]
        index_before = kv.index_k_with_scale_buffer[0].clone()
        mamba = runner.req_to_token_pool.mamba_pool
        mamba.cleared.clear()
        sched.run_batch(_fill_batch(8, 2, start=16))
        for buf, old in zip(kv.kv_buffer, before):
            self.assertTrue(bool((buf[16:24] == 0).all()))
            self.assertTrue(torch.equal(buf[:16], old[:16]) and torch.equal(buf[24:], old[24:]))
        index = kv.index_k_with_scale_buffer[0]
        self.assertTrue(bool((index[4:6] == 0).all()))
        self.assertTrue(torch.equal(index[:4], index_before[:4]) and torch.equal(index[6:], index_before[6:]))
        # Working slots 100, 101, the one tracked slot 200 (masked-off rows fall back to the working slot).
        self.assertEqual(mamba.cleared, [[100, 101, 200, 101]] * 2)

    def test_unsupported_layouts_refuse_at_install(self):
        def untransferable(sched):
            sched.tp_worker.model_runner.token_to_kv_pool.get_contiguous_buf_infos = lambda: ([123], None, None)

        def translating(sched):
            sched.tp_worker.model_runner.kv_index_translator.is_translating = True

        def undeclared(sched):
            sched.tp_worker.model_runner.model = object()

        with self.assertRaisesRegex(RuntimeError, "no zero-fill rule"):
            self._fill(before_install=untransferable)
        with self.assertRaisesRegex(RuntimeError, "directly"):
            self._fill(before_install=translating)
        with self.assertRaisesRegex(ValueError, "outside the vocabulary"):
            self._fill(token=11)
        with self.assertRaisesRegex(RuntimeError, "no exact output layout declaration"):
            self._fill(before_install=undeclared)

    def test_template_is_ready_at_boot_and_constant_equal_to_batch_stays_constant(self):
        sched, fill, _ = self._fill()
        self.assertTrue(fill._template.ready)
        # residual's fixed dim 3 equals bs here; it must never become per-request.
        sched.run_batch(_fill_batch(10, 3, max_new_tokens=4))
        sched.run_batch(_fill_batch(14, 3, max_new_tokens=4))
        self.assertEqual(fill._template.specs["residual"][0], (3, "T", 6))
        out = sched.run_batch(_fill_batch(16, 5))
        self.assertEqual(tuple(out.pp_hidden_states_proxy_tensors.tensors["residual"].shape), (3, 16, 6))

    def test_k3_declared_shapes_match_all_stages_and_constant_axes_never_become_symbols(self):
        from sglang.srt.managers.warmup_fill import _Template
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

        # ds-m23 dimensions, with synthetic taps exercising boundary deferral.
        capture_counts = [0, 1, 2, 2, 3, 4, 4]
        for rank in range(8):
            model = _fill_k3_model(rank)
            tmpl = _Template(model.get_warmup_fill_output_specs(torch.bfloat16, CaptureHiddenMode.FULL))
            self.assertTrue(tmpl.ready)
            for tokens, bs in ((16384, 1), (16377, 2), (1, 1), (7168, 7168)):
                with self.subTest(rank=rank, tokens=tokens, bs=bs):
                    outputs = {k: tmpl.zeros(k, tokens, bs, "meta") for k in tmpl.specs}
                    if rank < 7:
                        expected = {"hidden_states": (tokens, 7168), "attn_res_bank": (tokens, rank + 1, 7168)}
                        if capture_counts[rank]:
                            expected["dspark_hidden_states"] = (tokens, capture_counts[rank] * 7168)
                        self.assertEqual(tmpl.specs["attn_res_bank"][0], ("T", rank + 1, 7168))
                    else:
                        expected = {"next_token_logits": (bs, 163840), "hidden_states": (tokens, 43008)}
                        self.assertEqual(outputs["next_token_logits"].dtype, torch.float32)
                    self.assertEqual({k: tuple(v.shape) for k, v in outputs.items()}, expected)

    def test_b1_only_prelude_then_b1_b2_stream_has_templates_before_arm_on_all_eight_stages(self):
        from sglang.srt.managers.warmup_fill import WarmupFillCtl

        stages = []
        for rank in range(8):
            def configure(sched, rank=rank):
                sched.pp_group.rank_in_group = rank
                sched.tp_worker.model_runner.model = _fill_k3_model(rank, hidden=6, vocab=11)

            with self.assertLogs("sglang.srt.managers.warmup_fill", level="INFO") as logs:
                stage = self._fill(first=rank == 0, last=rank == 7, arm_file="not-armed", before_install=configure)
            self.assertTrue(any(f"output template PP{rank} source=KimiK3ForConditionalGeneration.get_warmup_fill_output_specs" in line for line in logs.output))
            self.assertTrue(stage[1]._template.ready)
            self.assertFalse(stage[1].active)
            stages.append(stage)

        # Same B=1-only prelude length as ds-m23. Small CPU tensors; full-size
        # metadata (including T=16384/16377) is checked in the preceding test.
        for i in range(312):
            batch, proxy = _fill_batch(16 if i % 2 == 0 else 13, 1), None
            for sched, fill, _ in stages:
                out = sched.run_batch(batch, proxy)
                proxy = out.pp_hidden_states_proxy_tensors
                self.assertTrue(fill._template.ready)
                self.assertEqual(fill.skipped_batches, 0)
        for _, fill, _ in stages:
            fill.on_ctl(WarmupFillCtl(kind="arm", reason="B1-only prelude complete"))
        for i in range(2000):
            tokens, bs = (16, 1) if i % 2 == 0 else (13, 2)
            batch, proxy = _fill_batch(tokens, bs), None
            for rank, (sched, _, _) in enumerate(stages):
                out = sched.run_batch(batch, proxy)
                proxy = out.pp_hidden_states_proxy_tensors
                if rank < 7:
                    self.assertEqual(tuple(proxy.tensors["attn_res_bank"].shape), (tokens, rank + 1, 6))
                else:
                    self.assertEqual(out.next_token_ids.tolist(), [7] * bs)
        self.assertEqual([fill.stats()["no_template_batches"] for _, fill, _ in stages], [0] * 8)
        self.assertEqual([fill.skipped_batches for _, fill, _ in stages], [2000] * 8)
        self.assertEqual([fill.skipped_tokens for _, fill, _ in stages], [29000] * 8)
        self.assertEqual([log.count("model_forward") for _, _, log in stages], [312] * 8)

    def test_k3_last_stage_capture_mode_selects_output_rows_without_learning(self):
        from sglang.srt.managers.warmup_fill import _Template
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

        model = _fill_k3_model(7)
        model.language_model.logits_processor.keep_last_hidden_states = True
        for mode, hidden_shape in ((CaptureHiddenMode.NULL, None), (CaptureHiddenMode.LAST, (2, 43008)), (CaptureHiddenMode.FULL, (17, 43008))):
            tmpl = _Template(model.get_warmup_fill_output_specs(torch.bfloat16, mode))
            self.assertEqual("hidden_states" in tmpl.specs, hidden_shape is not None)
            self.assertEqual("last_hidden_states" in tmpl.specs, mode.is_full())
            if hidden_shape is not None:
                self.assertEqual(tuple(tmpl.zeros("hidden_states", 17, 2, "meta").shape), hidden_shape)
        model.language_model.capture_aux_hidden_states = False
        model.language_model.model.dspark_layers_to_capture = None
        specs = model.get_warmup_fill_output_specs(torch.bfloat16, CaptureHiddenMode.FULL)
        self.assertEqual(specs["hidden_states"][0], ("T", 7168))
        self.assertNotIn("last_hidden_states", specs)

        # Exercise the installed forward's mode selection, not only the specs.
        def configure(sched):
            model = _fill_k3_model(7, hidden=6, vocab=11)
            model.language_model.logits_processor.keep_last_hidden_states = True
            sched.tp_worker.model_runner.model = model

        _, fill, _ = self._fill(last=True, before_install=configure)
        fb = _fill_batch(17, 2).fb
        fb.mm_input_embeds = torch.zeros(17, 6)
        for mode, expected in ((CaptureHiddenMode.NULL, None), (CaptureHiddenMode.LAST, (2, 36)), (CaptureHiddenMode.FULL, (17, 36))):
            fb.capture_hidden_mode = mode
            output = fill.fake_forward_raw(fb).logits_output
            self.assertEqual(None if output.hidden_states is None else tuple(output.hidden_states.shape), expected)
            self.assertIs(output.mm_input_embeds, fb.mm_input_embeds)
            self.assertEqual(output.last_hidden_states is not None, mode.is_full())
            self.assertEqual(output.next_token_logits.argmax(-1).tolist(), [7, 7])

    def test_later_stages_follow_pp0_and_the_last_stage_emits_the_fixed_token(self):
        pp0, fill0, _ = self._fill(first=True, last=False)
        pp1, fill1, log1 = self._fill(first=False, last=True)
        for tokens, bs in ((10, 2), (14, 4)):
            batch = _fill_batch(tokens, bs, max_new_tokens=4)
            out = pp0.run_batch(batch)
            pp1.run_batch(batch, out.pp_hidden_states_proxy_tensors)
        for max_new in (1, 4, 1):
            batch = _fill_batch(16, 2, max_new_tokens=max_new)
            out = pp0.run_batch(batch)
            log1.clear()
            res = pp1.run_batch(batch, out.pp_hidden_states_proxy_tensors)
            self.assertEqual("model_forward" in log1, max_new != 1)
            if max_new == 1:
                self.assertEqual(res.next_token_ids.tolist(), [7, 7])
        self.assertEqual((fill0.skipped_batches, fill1.skipped_batches), (2, 2))
        self.assertEqual((fill1.decision_mismatch, fill1.after_off_skips), (0, 0))

    def test_switch_off_is_relayed_in_band_and_final(self):
        import os
        import tempfile

        from sglang.srt.managers.warmup_fill import WarmupFillCtl

        with tempfile.TemporaryDirectory() as tmp:
            off = os.path.join(tmp, "off")
            pp0, fill0, log0 = self._fill(first=True, last=False, off_file=off)
            pp1, fill1, _ = self._fill(first=False, last=True)
            self._learn(pp0)
            self.assertEqual(pp0._poll_timeout_aborts(), [])
            open(off, "w").close()
            fill0._poll_at = 0.0
            reqs = pp0._poll_timeout_aborts()
            self.assertEqual([(r.kind, type(r)) for r in reqs], [("off", WarmupFillCtl)])
            # Each stage processes the same relayed request list before its next batch.
            for sched in (pp0, pp1):
                for req in reqs:
                    sched._request_dispatcher(req)
            self.assertFalse(fill0.active or fill1.active)
            self.assertNotIn("_forward_raw", vars(pp0.tp_worker.model_runner))
            self.assertNotIn("_poll_timeout_aborts", vars(pp0))
            os.remove(off)
            fill0.on_ctl(WarmupFillCtl(kind="arm", reason="re-arm must not reopen"))
            fill0.on_ctl(WarmupFillCtl(kind="off", reason="again"))
            log0.clear()
            out = pp0.run_batch(_fill_batch(16, 2))
            self.assertIn("model_forward", log0)
            self.assertNotIn("__warmup_fill__", out.pp_hidden_states_proxy_tensors.tensors)
            self.assertFalse(fill0.active)
            # A tag that arrives after this stage's latch is a violation, counted, never silent.
            proxy = out.pp_hidden_states_proxy_tensors
            proxy.tensors["__warmup_fill__"] = 1
            pp1.run_batch(_fill_batch(16, 2), proxy)
            self.assertEqual((fill1.after_off_skips, fill1.decision_mismatch), (1, 1))
            self.assertEqual(fill0.stats()["after_off_skips"], 0)

    def test_arm_file_then_request_count_latch_off_on_every_stage_alike(self):
        import os
        import tempfile

        from unittest import mock

        from sglang.srt.managers import warmup_fill

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(warmup_fill, "_GENERATE_TYPES", (_FillGen,)):
            arm = os.path.join(tmp, "arm")
            stages = [self._fill(first=i == 0, last=i == 1, arm_file=arm, max_reqs=3) for i in range(2)]
            (pp0, fill0, _), (pp1, fill1, _) = stages
            self.assertFalse(fill0.active or fill1.active)
            self._learn(pp0)
            self.assertEqual(fill0.skipped_batches, 0)
            open(arm, "w").close()
            fill0._poll_at = 0.0
            relay = pp0._poll_timeout_aborts()
            self.assertEqual([r.kind for r in relay], ["arm"])
            gen = [_FillGen() for _ in range(4)]
            for g in gen:
                g.rid = "req"
            health = _FillGen()
            health.rid = "HEALTH_CHECK_1"
            for sched in (pp0, pp1):
                for req in relay + gen[:2] + [health] + gen[2:3]:
                    sched._request_dispatcher(req)
            self.assertTrue(fill0.active and fill1.active)
            out = pp0.run_batch(_fill_batch(16, 2))
            self.assertIn("__warmup_fill__", out.pp_hidden_states_proxy_tensors.tensors)
            # Request 4 > SGLANG_WARMUP_FILL_MAX_REQS latches every stage off before it is queued.
            for sched, fill in ((pp0, fill0), (pp1, fill1)):
                sched._request_dispatcher(gen[3])
                self.assertFalse(fill.active)
                # The health check is queued but never counted.
                self.assertEqual((fill.reqs_after_arm, len(sched.queued)), (4, 5))
            self.assertNotIn("_forward_raw", vars(pp1.tp_worker.model_runner))
            self.assertEqual(fill0.off_reason, "generate request 4 > SGLANG_WARMUP_FILL_MAX_REQS")

    def test_class_level_hook_installed_after_fill_still_runs_underneath(self):
        from unittest import mock

        sched, fill, log = self._fill()
        orig = _FillSched.run_batch

        def around(self_, batch, pp_proxy_tensors=None):
            log.append("plugin_around")
            return orig(self_, batch, pp_proxy_tensors)

        with mock.patch.object(_FillSched, "run_batch", around):
            sched.run_batch(_fill_batch(10, 2, max_new_tokens=4))
        self.assertEqual(log[0], "plugin_around")

    def test_fill_off_installs_nothing(self):
        from sglang.srt.environ import envs
        from sglang.srt.managers.scheduler import Scheduler

        sched = _FillSched(True, False, [])
        with envs.SGLANG_WARMUP_FILL.override(False):
            Scheduler.init_warmup_fill(sched)
        self.assertIsNone(sched.warmup_fill)
        self.assertNotIn("run_batch", vars(sched))
        self.assertNotIn("_forward_raw", vars(sched.tp_worker.model_runner))
        self.assertEqual(len(sched._request_dispatcher._mapping), 1)

if __name__ == "__main__":
    unittest.main()
