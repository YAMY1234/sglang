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


class _Fence:
    """A send work: wait() records which waiter waited it, and when."""

    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait(self):
        self.log.append(self.name)


class TestPPSendPool(CustomTestCase):
    """SGLANG_PP_SEND_POOL (PD prefill, decoupled stages): the model runner allocates a stage's send pool and its CE
    input ring before the KV plan, which then counts them; the scheduler retires each sent bank's slot behind the
    sends that read it, and a window of W un-waited rounds with W + 1 slots never makes a forward wait on the host."""

    def _pool(self, slots, log=None, blocks=2, tokens=4):
        from sglang.srt.layers.layer_boundary.residual.attn_bank import AttnBankPool

        stream = SimpleNamespace(name="forward", wait_stream=lambda other: None)
        return AttnBankPool(
            slots=slots,
            max_tokens=tokens,
            blocks=blocks,
            hidden_size=8,
            captures=1,
            sends=True,
            dtype=torch.float32,
            device="cpu",
            current_stream=lambda: stream,
        )

    def _sender(self, pool, ce_push):
        from sglang.srt.managers import pp_ce_push

        log, gloo = [], []
        scheduler = SchedulerPPMixin()
        scheduler.scheduler_stage_metrics = None
        scheduler.pp_comm_stream_ctx = nullcontext()
        scheduler.launch_event = "forward-end"
        scheduler.pp_group = SimpleNamespace(
            rank_in_group=2,
            world_size=8,
            send_object=lambda meta, dst, async_send: [
                parallel_state.P2PWork(_CountedWork(), torch.zeros(1))
            ],
        )
        scheduler._pp_ce_release_input = lambda nccl_send_work=None: None
        scheduler._pp_send_pool = pool
        if ce_push:
            scheduler._pp_ce = SimpleNamespace(
                fits=lambda tensors: True,
                push=lambda tensors, ready_event: (
                    [],
                    pp_ce_push.PushWork(_Fence(f"push{len(log)}", log), list(tensors.values())),
                ),
            )
        else:
            scheduler._pp_ce = None
            scheduler._pp_send_dict_to_next_stage = lambda tensors, **kw: [
                parallel_state.P2PWork(_CountedWork(), torch.zeros(1)),
                _FakeP2PWork(f"nccl{len(log)}", log),
            ]
        return scheduler, log

    def _send(self, scheduler, views):
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

        proxy = PPProxyTensors(
            {
                "hidden_states": views.head,
                "attn_res_bank": views.bank,
                "dspark_hidden_states": views.captures,
            }
        )
        scheduler._pp_send_proxy_to_next_stage(
            SimpleNamespace(pp_hidden_states_proxy_tensors=proxy, can_run_cuda_graph=False)
        )

    def test_a_sent_bank_retires_its_slot_behind_its_device_sends_only(self):
        """The push (or the NCCL tensor sends of a fallback) are the slot's fences; the gloo metadata sends are not
        (their second wait never returns), and the send window waits them as before."""
        for ce_push in (True, False):
            with self.subTest(ce_push=ce_push):
                pool = self._pool(1)
                scheduler, log = self._sender(pool, ce_push)
                self._send(scheduler, pool.acquire(4))
                gloo = [w.work for w in scheduler.send_proxy_work if w.payload is not None and getattr(w.payload, "is_cpu", False)]
                self.assertEqual(log, [])
                pool.acquire(4)
                self.assertEqual(log, ["push0" if ce_push else "nccl0"])
                self.assertTrue(gloo)
                self.assertEqual([w.waits for w in gloo], [0] * len(gloo))
                # A bank that is no pool slot (a graph's, or one over the budget) retires nothing.
                views = pool.acquire(4)
                from sglang.srt.layers.layer_boundary.residual.attn_bank import PPSendViews

                self._send(scheduler, PPSendViews(torch.zeros(4, 2, 8), views.head, views.captures))
                log.clear()
                pool.acquire(4)
                self.assertEqual(log, [])

    def test_a_window_of_w_rounds_and_w_plus_1_slots_waits_every_fence_first_in_the_window(self):
        """The PD prefill loop's order: commit the previous round's sends into the window (waiting the rounds beyond
        W), run the forward (it takes a slot), send. With W + 1 slots a forward only waits sends the window has waited
        already: a gated push is enqueued by then, so its wait is a stream wait, never a host wait."""
        for window_size in (1, 2, 3):
            with self.subTest(window=window_size):
                log = []
                pool = self._pool(window_size + 1)
                window = PPSendWindow(window_size)
                pending = []
                for seq in range(12):
                    window.push(pending)
                    waited_by_window = set(log)
                    log.clear()
                    views = pool.acquire(4)
                    fences = list(log)
                    log.clear()
                    self.assertTrue(set(fences) <= waited_by_window, (seq, fences, waited_by_window))
                    if seq > window_size:
                        self.assertEqual(fences, [f"send{seq - window_size - 1}"])
                    fence = _Fence(f"send{seq}", log)
                    pool.retire(views.bank, [fence])
                    pending = [SimpleNamespace(work=fence)]

    def test_the_runner_allocates_the_pool_and_ring_before_the_kv_plan(self):
        from unittest.mock import patch

        from sglang.srt.environ import envs
        from sglang.srt.managers import pp_ce_push
        from sglang.srt.model_executor import model_runner as mr

        order = []
        runner = SimpleNamespace(
            alloc_pp_send_buffers=lambda: order.append("send buffers"),
            init_kv_cache_configurator=lambda layout: order.append("configurator"),
            kv_cache_configurator=SimpleNamespace(
                configure=lambda pre_model_load_memory: order.append("plan")
                or SimpleNamespace(
                    max_total_num_tokens=1,
                    max_running_requests=1,
                    req_to_token_pool=None,
                    token_to_kv_pool=None,
                    token_to_kv_pool_allocator=None,
                    memory_pool_config=None,
                    unified_memory_pool=None,
                )
            ),
            pre_model_load_memory=276.2,
            is_hybrid_swa=False,
            _init_post_memory_pool_components=lambda: None,
        )
        mr.ModelRunner.alloc_memory_pool(runner)
        self.assertEqual(order, ["send buffers", "configurator", "plan"])

        # K3.1 PP6 of 8: window 2 -> 3 slots of the token budget, the DFLASH taps before init_attention_backends sets
        # them, and a 2-slot ring sized like the scheduler's ("auto": the previous stage's proxy, all-gathered).
        calls, alloc = [], []
        proxy_units = [3, 4, 6, 7, 9, 11, 12, 8]
        model = SimpleNamespace(
            alloc_pp_send_pool=lambda **kw: calls.append(kw) or SimpleNamespace(stats=lambda: {"mib": 1}),
            pp_proxy_bytes_per_token=lambda itemsize, capture_layers=None: proxy_units[6] * 7168 * itemsize,
        )

        def runner_for(**overrides):
            fields = dict(
                is_draft_worker=False,
                pp_send_pool=None,
                model=model,
                spec_aux_config=SimpleNamespace(dflash_use_aux_hidden_state=True, dflash_target_layer_ids=[2, 30]),
                model_config=SimpleNamespace(dtype=torch.bfloat16),
                device="cpu",
            )
            fields.update(overrides)
            return SimpleNamespace(**fields)

        def gather(out, value, group):
            out[:] = [u * 7168 * 2 * 32768 for u in proxy_units]

        group = SimpleNamespace(rank_in_group=6, world_size=8, cpu_group=None)
        parallel = SimpleNamespace(pp_size=8, pp_async_batch_depth=0, attn_tp_size=1, pp_group=group, pp_rank=6)
        schedule = SimpleNamespace(max_prefill_tokens=32768, chunked_prefill_size=32768)
        disagg = SimpleNamespace(disaggregation_mode="prefill")
        with patch.object(mr, "get_parallel", lambda: parallel), patch.object(
            mr, "get_schedule", lambda: schedule
        ), patch.object(mr, "get_disagg", lambda: disagg), patch.object(
            torch.cuda, "is_available", lambda: True
        ), patch.object(torch.cuda, "current_device", lambda: 0), patch.object(
            torch.distributed, "all_gather_object", gather
        ), patch.object(
            pp_ce_push, "_alloc_exported", lambda device_id, nbytes: alloc.append(nbytes) or (1 << 40, nbytes, b"fab")
        ), envs.SGLANG_PP_DECOUPLE_HOST.override(True), envs.SGLANG_PP_CE_PUSH.override(
            True
        ), envs.SGLANG_PP_COMM_OVERLAP.override(True), envs.SGLANG_PP_CE_PUSH_SLOT_MB.override("auto"):
            mr.ModelRunner.alloc_pp_send_buffers(runner := runner_for())
            self.assertEqual(
                calls,
                [dict(slots=3, max_tokens=32768, dtype=torch.bfloat16, device="cpu", capture_layers=[2, 30])],
            )
            self.assertEqual(alloc, [2 * 4930 << 20])
            self.assertEqual(pp_ce_push._preallocated_rings.pop(0), (1 << 40, 2 * 4930 << 20, b"fab"))
            # Once only; and not for a draft runner, a non-PD or non-decoupled stage, or with the switch off.
            mr.ModelRunner.alloc_pp_send_buffers(runner)
            for skipped, context in (
                (runner_for(is_draft_worker=True), nullcontext()),
                (runner_for(), patch.object(disagg, "disaggregation_mode", "null")),
                (runner_for(), envs.SGLANG_PP_DECOUPLE_HOST.override(False)),
                (runner_for(), envs.SGLANG_PP_SEND_POOL.override(False)),
            ):
                with context:
                    mr.ModelRunner.alloc_pp_send_buffers(skipped)
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(alloc), 1)

    def test_setup_takes_the_preallocated_ring_when_it_holds_the_slots(self):
        from unittest.mock import patch

        from sglang.srt.managers import pp_ce_push
        from sglang.srt.managers.pp_ce_push import PPCEPush

        def stage(ring_bytes):
            ce = PPCEPush.__new__(PPCEPush)
            ce.rank, ce.device_id, ce.slots, ce.ring_bytes = 6, 0, 2, ring_bytes
            ce.has_prev, ce.has_next, ce.credit_k = True, False, 0
            ce.full_va = ce.free_va = None
            ce._exports = {}
            return ce

        alloc = []
        with patch.object(
            pp_ce_push, "_alloc_exported", lambda device_id, nbytes: alloc.append(nbytes) or (len(alloc) << 40, nbytes, b"new")
        ), patch.object(PPCEPush, "_zero", lambda self, va, nbytes: None), patch.object(
            torch.cuda, "synchronize", lambda device=None: None
        ):
            pp_ce_push._preallocated_rings[0] = (7 << 40, 4096, b"early")
            ce = stage(4096)
            exports = ce.allocate()
            self.assertEqual((ce.ring_va, exports["ring"]), (7 << 40, (b"early", 4096)))
            self.assertEqual(alloc, [8])  # only the full flags
            # A ring planned smaller than the slots now asked for is not used.
            pp_ce_push._preallocated_rings[0] = (7 << 40, 2048, b"early")
            alloc.clear()
            with self.assertLogs("sglang.srt.managers.pp_ce_push", "WARNING"):
                ce = stage(4096)
                ce.allocate()
            self.assertEqual(alloc, [4096, 8])
            self.assertNotIn(0, pp_ce_push._preallocated_rings)

    def _configurator(self, device):
        from sglang.srt.mem_cache import kv_cache_configurator as kc

        conf = kc.KVCacheConfigurator.__new__(kc.KVCacheConfigurator)
        conf.device, conf.gpu_id, conf.mambaish_config = device, 0, None
        conf.model_config = SimpleNamespace(is_multimodal=False)
        return kc, conf

    def _planner_context(self, kc, free_gb=None):
        from contextlib import ExitStack
        from unittest.mock import patch

        prefill = SimpleNamespace(full_prefill_max_req=None, backend=None)
        stack = ExitStack()
        for name, value in (
            ("get_parallel", SimpleNamespace(launch_world_size=1, world_group=SimpleNamespace(cpu_group=None))),
            ("get_schedule", SimpleNamespace(mem_fraction_static=0.8345, prefill_max_requests=None, max_mamba_cache_size=None)),
            ("get_exec", SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(prefill=prefill)))),
            ("get_disagg", SimpleNamespace(disaggregation_mode="prefill")),
            ("get_mm", SimpleNamespace(mm_feature_transport=None)),
        ):
            stack.enter_context(patch.object(kc, name, lambda value=value: value))
        if free_gb is not None:
            stack.enter_context(patch.object(kc, "get_available_gpu_memory", lambda *a, **k: free_gb()))
        return stack

    def test_the_kv_plan_has_exactly_the_preallocated_bytes_less(self):
        """The plan's budget is free memory less the runtime slack: buffers allocated before it come off it byte for
        byte (K3.1 PP6: a 3-slot pool of 12 x 448 MiB and a 2 x 4930 MiB ring, 25,988 MiB)."""
        kc, conf = self._configurator("cuda")
        device_free = [81.73 * (1 << 30)]
        with self._planner_context(kc, lambda: device_free[0] / (1 << 30)):
            before = conf._profile_available_bytes(276.2)
            pool = 3 * 12 * 448 << 20
            ring = 2 * 4930 << 20
            device_free[0] -= pool + ring
            after = conf._profile_available_bytes(276.2)
        self.assertLessEqual(abs(before - after - (pool + ring)), 1)  # int() of a float in GiB
        self.assertEqual((pool + ring) >> 20, 25988)

    @unittest.skipUnless(torch.cuda.is_available(), "device free memory (run on a GPU claim)")
    def test_on_a_gpu_the_plan_drops_by_the_pool_and_ring_it_measures(self):
        from sglang.srt.layers.layer_boundary.residual.attn_bank import AttnBankPool
        from sglang.srt.managers import pp_ce_push

        kc, conf = self._configurator("cuda")
        conf.gpu_id = torch.cuda.current_device()
        with self._planner_context(kc):
            before = conf._profile_available_bytes(276.2)
            pool = AttnBankPool(
                slots=3, max_tokens=4096, blocks=6, hidden_size=7168, captures=4, sends=True,
                dtype=torch.bfloat16, device="cuda",
            )
            after_pool = conf._profile_available_bytes(276.2)
            group = SimpleNamespace(rank_in_group=1, world_size=2)
            ring = pp_ce_push.preallocate_ring(
                pp_group=group, device_id=conf.gpu_id, slots=2, slot_mb=[0, 2 + (4096 * 11 * 7168 * 2 >> 20)]
            )
            after_ring = conf._profile_available_bytes(276.2)
        pp_ce_push._preallocated_rings.pop(conf.gpu_id, None)
        self.assertEqual(pool.nbytes, 3 * 4096 * 11 * 7168 * 2)
        # Allocations here are 2 MiB multiples: the allocator and the driver round nothing.
        self.assertLessEqual(abs(before - after_pool - pool.nbytes), 1, (before, after_pool, pool.nbytes))
        if ring:
            self.assertLessEqual(abs(after_pool - after_ring - ring), 1, (after_pool, after_ring, ring))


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


class TestPPAdmitCounters(CustomTestCase):
    """pp_bubble_diag: the prefill admission loop counts the requests it reached, each skip by
    reason, how each pass ended, and the passes that then return no batch; nothing with the diag off."""

    def test_counters_are_in_the_interval_line_and_reset(self):
        from sglang.srt.managers.pp_bubble_diag import PPBubbleDiag

        diag = PPBubbleDiag(pp_rank=0, chunk_budget=1000)
        diag.admit_skip["headroom"] += 3
        diag.note_admit_stop("full_seq", 9)
        diag.note_admit_stop("exhausted", 4)
        diag.admit_nobatch["empty"] += 1
        stats = diag.snapshot(1.0)
        self.assertEqual(stats["admit_scanned"], 13)
        self.assertEqual(stats["admit_skip"], {"headroom": 3})
        self.assertEqual(stats["admit_stop"], {"full_seq": 1, "exhausted": 1})
        self.assertEqual(stats["admit_nobatch"], {"empty": 1})
        diag._reset()
        stats = diag.snapshot(1.0)
        self.assertEqual(
            (stats["admit_scanned"], stats["admit_skip"], stats["admit_stop"], stats["admit_nobatch"]),
            (0, {}, {}, {}),
        )

    def _run(self, queue, *, cap=8, rows=100, hicache=False, diag_on=True, shortfall=1):
        """One real _get_new_batch_prefill_raw pass over fakes. Each request's `v` is its add_one_req
        verdict: ok (admitted, CONTINUE), spend (admitted, then the chunk budget is spent), nokv
        (refused, NO_TOKEN); flags: noroom (no decode headroom), wait (prefetch not done), pool
        (other pooling mode), reissue, nostage."""
        import inspect
        from unittest.mock import patch

        from sglang.srt.managers import pp_bubble_diag, scheduler as scheduler_mod
        from sglang.srt.managers.pp_bubble_diag import PPBubbleDiag
        from sglang.srt.managers.schedule_policy import AddReqResult
        from sglang.srt.managers.scheduler import Scheduler

        class Adder:
            def __init__(self, *args, **kwargs):
                self.can_run_list, self.preempt_list = [], []
                self.new_chunked_req, self.spent = None, False

            def budget_state(self):
                return AddReqResult.OTHER if self.spent else AddReqResult.CONTINUE

            def add_one_req(self, req, has_chunked_req, truncation_align_size):
                if req.v == "nokv":
                    return AddReqResult.NO_TOKEN
                self.can_run_list.append(req)
                self.spent = req.v == "spend"
                return AddReqResult.CONTINUE

        def fake_req(i, v="ok", *flags):
            return SimpleNamespace(
                rid=i, v=v, flags=flags, pending_bootstrap=True, disagg_admit_noted=False,
                token_indices_to_pool=[0] if "pool" in flags else None, beam_group=None,
                kv=SimpleNamespace(holds_kv=False), cache_request_handle=i, origin_input_ids=[0] * 4,
                time_stats=SimpleNamespace(
                    observe_storage_prefetch_ready=lambda d: None,
                    observe_storage_staging_ready=lambda d: None,
                ),
                init_next_round_input=lambda tree_cache: None,
            )

        reqs = [fake_req(i, *q) if isinstance(q, tuple) else fake_req(i, q) for i, q in enumerate(queue)]
        tree_cache = SimpleNamespace(
            buffer_pipeline=(
                SimpleNamespace(prepare_staged_prefetch=lambda r: "nostage" not in r.flags)
                if hicache
                else None
            ),
            check_prefetch_progress=lambda h: "wait" not in reqs[h].flags,
            prefetch_skip_reason=lambda h: "prefetch_running",
            pop_prefetch_loaded_span=lambda h: (0, 0),
        )
        running_batch = SimpleNamespace(batch_is_full=False, reqs=[], is_empty=lambda: True)
        sched = SimpleNamespace(
            grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
            enable_priority_preemption=False, is_hybrid_swa=False, waiting_queue=reqs, chunked_req=None,
            min_free_slots_delayer=None, policy=SimpleNamespace(calc_priority=lambda *a, **k: None),
            disagg_prefill_bootstrap_queue=None, processed_tokens_counter=None, chunked_prefill_size=1000,
            dynamic_chunk_sizer=None, pp_min_chunked_prefill_size=None,
            tp_worker=SimpleNamespace(model_runner=SimpleNamespace(attn_backend=SimpleNamespace())),
            get_prefill_adder_class=lambda: Adder, page_size=64, tree_cache=tree_cache,
            token_to_kv_pool_allocator=None, new_token_ratio_tracker=SimpleNamespace(current=0.5),
            max_prefill_tokens=1000, is_mixed_chunk=False, priority_scheduling_preemption_threshold=0,
            max_prefill_bs=64, max_running_requests=64, dllm_config=None, enable_lora=False,
            req_to_token_pool=SimpleNamespace(available_size=lambda: rows),
            beam_coordinator=SimpleNamespace(pending_member_rows=lambda b: 0),
            enable_hicache_storage=hicache, enable_lmcache=False, enable_unified_cache_external_linker=True,
            _decode_credits=object(), _pp_pd_decode_left=lambda: {},
            _pp_pd_decode_room=lambda r, left: None if "noroom" in r.flags else [1 << 30, 1 << 30],
            _prefetch_after_device_hit_loss=lambda r: "reissue" in r.flags,
            _revert_unadmitted_mamba=lambda r: None, truncation_align_size=None,
            _prefill_kv_shortfall=lambda can_run, prior: shortfall,
            _defer_unallocatable_prefill=lambda *a: None, _add_request_to_queue=lambda r: None,
        )
        for name in ("get_num_allocatable_reqs", "_admit_full_reason", "_admit_add_reason"):
            setattr(sched, name, getattr(Scheduler, name).__get__(sched))
        diag = PPBubbleDiag(pp_rank=0) if diag_on else None
        with patch.object(pp_bubble_diag, "_diag", diag), patch.object(
            scheduler_mod, "get_parallel", lambda: SimpleNamespace(pp_max_micro_batch_size=cap)
        ), patch.object(
            scheduler_mod, "get_schedule", lambda: SimpleNamespace(prefill_max_requests=None)
        ), patch.object(scheduler_mod, "park_chunked_prefill_enabled", lambda: False):
            batch, _ = Scheduler._get_new_batch_prefill_raw(
                sched, prefill_delayer_single_pass=None, running_batch=running_batch
            )
        self.assertIsNone(batch)
        headroom = "_pp_pd_decode_room" in inspect.getsource(Scheduler._get_new_batch_prefill_raw)
        if diag is None:
            return None, headroom
        s = diag.snapshot(1.0)
        return (s["admit_scanned"], s["admit_skip"], s["admit_stop"], s["admit_nobatch"]), headroom

    def test_each_skip_and_stop_is_counted(self):
        got, headroom = self._run(
            [("ok", "noroom"), ("ok", "wait"), "ok", ("ok", "pool"), "nokv", "ok"]
        )
        skips = {"prefetch": 1, "pool_mode": 1}
        if headroom:  # SGLANG_PD_DECODE_HEADROOM trees only
            skips["headroom"] = 1
        self.assertEqual(got, (5, skips, {"kv": 1}, {"kv_shortfall": 1}))

    def test_the_cap_that_filled_the_batch(self):
        self.assertEqual(self._run(["ok"] * 4, cap=2)[0], (3, {}, {"full_seq": 1}, {"kv_shortfall": 1}))
        self.assertEqual(self._run(["ok"] * 4, rows=2)[0], (3, {}, {"full_rows": 1}, {"kv_shortfall": 1}))
        # Equal budgets count as the seq cap.
        self.assertEqual(self._run(["ok"] * 4, cap=2, rows=2)[0][2], {"full_seq": 1})
        self.assertEqual(self._run(["ok"], rows=0)[0], (0, {}, {"pre_full_rows": 1}, {}))
        self.assertEqual(self._run(["ok"], cap=0)[0], (0, {}, {"pre_full_seq": 1}, {}))

    def test_budget_exhausted_and_empty_passes(self):
        # The candidate spent the budget (it went in), or the next one found it spent at the loop top.
        self.assertEqual(self._run(["ok", "spend", "ok"])[0][:3], (3, {}, {"budget": 1}))
        self.assertEqual(self._run([("ok", "wait")] * 3)[0], (3, {"prefetch": 3}, {"exhausted": 1}, {"empty": 1}))
        self.assertEqual(self._run(["ok", "ok"])[0][2], {"exhausted": 1})
        self.assertEqual(self._run([])[0], (0, {}, {"pre_empty": 1}, {}))
        self.assertEqual(self._run(["nokv"])[0], (1, {}, {"kv": 1}, {"empty": 1}))

    def test_hicache_skips(self):
        got, _ = self._run([("ok", "wait"), ("ok", "reissue"), ("ok", "nostage"), "ok"], hicache=True)
        self.assertEqual(got[:2], (4, {"prefetch": 1, "reissue": 1, "staging": 1}))

    def test_add_verdict_names(self):
        from sglang.srt.managers.schedule_policy import AddReqResult
        from sglang.srt.managers.scheduler import Scheduler

        verdict = Scheduler._admit_add_reason
        plain = SimpleNamespace(chunked_req=None)
        adder = SimpleNamespace(new_chunked_req=None)
        self.assertEqual(verdict(plain, AddReqResult.NO_TOKEN, False, adder), "kv")
        self.assertEqual(verdict(plain, AddReqResult.NO_TOKEN, True, adder), "kv_after")
        self.assertEqual(verdict(plain, AddReqResult.OTHER, True, adder), "budget")
        self.assertEqual(verdict(plain, AddReqResult.OTHER, False, adder), "other")
        chunked = SimpleNamespace(chunked_req=object())
        self.assertEqual(verdict(chunked, AddReqResult.OTHER, False, adder), "chunk_one")
        second = SimpleNamespace(new_chunked_req=object())
        self.assertEqual(verdict(plain, AddReqResult.OTHER, False, second), "chunk_second")

    def test_full_flag_set_before_the_count(self):
        from unittest.mock import patch

        from sglang.srt.managers import scheduler as scheduler_mod
        from sglang.srt.managers.scheduler import Scheduler

        sched = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(available_size=lambda: 50),
            beam_coordinator=SimpleNamespace(pending_member_rows=lambda b: 0),
            running_batch=None,
        )
        sched.get_num_allocatable_reqs = Scheduler.get_num_allocatable_reqs.__get__(sched)
        with patch.object(
            scheduler_mod, "get_parallel", lambda: SimpleNamespace(pp_max_micro_batch_size=8)
        ):
            self.assertEqual(Scheduler._admit_full_reason(sched, 1, 0, None, None), "full_flag")
            self.assertEqual(Scheduler._admit_full_reason(sched, 8, 0, None, None), "full_seq")
            # Running requests take micro-batch slots first.
            self.assertEqual(Scheduler._admit_full_reason(sched, 3, 5, None, None), "full_seq")

    def test_diag_off_counts_nothing(self):
        got, _ = self._run([("ok", "noroom"), ("ok", "wait"), "nokv"], diag_on=False)
        self.assertIsNone(got)


if __name__ == "__main__":
    unittest.main()
