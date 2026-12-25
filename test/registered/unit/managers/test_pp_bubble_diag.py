"""PP bubble diag: the GPU gap between forwards is split by the host timeline into
parts that add up to the gap, and the switch off leaves the scheduler untouched."""

import random
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.managers import pp_bubble_diag
from sglang.srt.managers.pp_bubble_diag import LABELS, PPBubbleDiag
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MS = 1_000_000
GPU_SHIFT_MS = 12_345.0  # the GPU clock is not the host clock


@dataclass(kw_only=True, slots=True, frozen=True)
class _Receiver:
    """Refuses attribute writes, as SchedulerRequestReceiver does."""

    pending: bool = True

    def recv_requests(self):
        return "recv"

    def has_pending(self):
        return self.pending


class _Event:
    """A completed timing event at GPU time ``t`` (ms)."""

    def __init__(self, t):
        self.t = t

    def elapsed_time(self, other):
        return other.t - self.t


class _Clock:
    def __init__(self):
        self.ns = 0

    def __call__(self):
        return self.ns

    def at(self, ms):
        self.ns = int(ms * MS)


def _diag(loop_size=4):
    clock = _Clock()
    return PPBubbleDiag(
        pp_rank=1, loop_size=loop_size, interval_s=10.0, clock=clock
    ), clock


def _forward(d, clock, rec_ms, gpu_start_ms, gpu_end_ms):
    """A device-timer interval recorded on the host at rec_ms, run on the GPU later."""
    clock.at(rec_ms)
    iv = SimpleNamespace(
        start_event=_Event(gpu_start_ms + GPU_SHIFT_MS),
        end_event=_Event(gpu_end_ms + GPU_SHIFT_MS),
    )
    d.on_interval_start(iv)
    return iv


class TestGapSplit(unittest.TestCase):
    def test_synthetic_trace(self):
        d, clock = _diag()
        iv1 = _forward(d, clock, 10, 10, 100)
        # Gap 1, GPU [100, 150): recv 20, admission 20, result wait (ring not
        # full) 5, then the forward is enqueued at 145 and starts at 150 (q 5).
        clock.at(12), d.switch("o")
        clock.at(100), d.switch("b")
        clock.at(120), d.switch("a")
        clock.at(140), d.switch("c")
        iv2 = _forward(d, clock, 145, 150, 250)
        d.switch("o")
        d.on_interval_ready(iv1)
        d.on_interval_ready(iv2)
        # Gap 2, GPU [250, 300): an iteration with nothing queued [250, 280),
        # a KV wait 10, admission 10; the start runs as soon as it is recorded.
        clock.at(250), d.begin_iteration(), d.switch("a")
        clock.at(260), d.mark_idle()
        clock.at(270), d.switch("o")
        clock.at(280), d.begin_iteration(), d.switch("e")
        clock.at(290), d.switch("a")
        iv3 = _forward(d, clock, 300, 300, 400)
        d.on_interval_ready(iv3)
        clock.at(420)
        with patch.object(pp_bubble_diag.logger, "info") as log:
            stats = d.flush()
        self.assertEqual(log.call_count, 1)
        self.assertEqual(stats["n_gap"], 2)
        self.assertAlmostEqual(stats["fwd_ms"], 290.0)
        self.assertAlmostEqual(stats["gap_ms"], 100.0)
        want = {"a": 30, "b": 20, "c": 5, "e": 10, "f": 30, "q": 5}
        for k in LABELS:
            self.assertAlmostEqual(stats["gap"][k], want.get(k, 0.0), places=3, msg=k)
        self.assertEqual(stats["idle_iters"], 1)

    def test_empty_pick_ahead_after_a_launch_is_not_idle(self):
        # pp_pick_ahead: the iteration launches, then finds no batch for the next
        # slot. Its time keeps its labels; the next, empty iteration is f.
        d, clock = _diag()
        clock.at(1), d.begin_iteration()
        clock.at(2), d.switch("a")
        d.n_launch += 1
        clock.at(12), d.mark_idle()
        clock.at(13), d.switch("c")
        clock.at(20), d.begin_iteration()
        clock.at(22), d.switch("a")
        clock.at(24), d.mark_idle()
        host = d._host_totals(2 * MS, 40 * MS)
        self.assertEqual(
            {k: v / MS for k, v in host.items() if v}, {"a": 11, "c": 9, "f": 18}
        )
        self.assertEqual(d.idle_iters, 1)

    def test_parts_add_up_on_random_traces(self):
        rng = random.Random(7)
        for _ in range(50):
            d, clock = _diag()
            t, gpu, gaps, ivs, n = 1.0, 1.0, 0.0, [], 0
            for _ in range(rng.randint(2, 30)):
                for _ in range(rng.randint(0, 6)):
                    t += rng.uniform(0.0, 5.0)
                    clock.at(t)
                    d.switch(rng.choice("abcdefso"))
                    if rng.random() < 0.1:
                        d.mark_idle()
                    if rng.random() < 0.1:
                        d.begin_iteration()
                t += rng.uniform(0.0, 3.0)
                start = max(gpu, t) + rng.choice([0.0, rng.uniform(0.0, 4.0)])
                gaps += start - gpu if n else 0.0
                n += 1
                gpu = start + rng.uniform(1.0, 50.0)
                ivs.append(_forward(d, clock, t, start, gpu))
                for _ in range(rng.randint(0, 2)):
                    if ivs:
                        d.on_interval_ready(ivs.pop(0))
                t = max(t, gpu - rng.uniform(0.0, 40.0))
            for iv in ivs:
                d.on_interval_ready(iv)
            clock.at(max(t, gpu) + 1)
            with patch.object(pp_bubble_diag.logger, "info"):
                stats = d.flush()
            self.assertAlmostEqual(stats["gap_ms"], gaps, places=2)
            self.assertAlmostEqual(sum(stats["gap"].values()), gaps, places=2)

    def test_gap_across_windows(self):
        d, clock = _diag()
        iv1 = _forward(d, clock, 0, 0, 50)
        d.on_interval_ready(iv1)
        clock.at(60), d.switch("b")
        with patch.object(pp_bubble_diag.logger, "info"):
            first = d.flush()
        clock.at(80), d.switch("a")
        iv2 = _forward(d, clock, 90, 90, 150)
        d.on_interval_ready(iv2)
        clock.at(160)
        with patch.object(pp_bubble_diag.logger, "info"):
            second = d.flush()
        self.assertEqual(first["n_gap"], 0)
        self.assertAlmostEqual(second["gap_ms"], 40.0)
        self.assertAlmostEqual(second["gap"]["b"], 20.0)
        self.assertAlmostEqual(second["gap"]["a"], 10.0)
        # The window processing itself ran inside the gap.
        self.assertAlmostEqual(second["gap"]["o"] + second["gap"]["x"], 10.0)

    def test_call_sites_split_each_letter(self):
        d, clock = _diag()
        iv1 = _forward(d, clock, 0, 0, 50)
        clock.at(50), d.switch("b.rel")
        clock.at(60), d.switch("o.xfer")
        clock.at(62), d.switch("b.req")
        clock.at(70), d.switch("s.proxy")
        clock.at(71), d.switch("a.launch")
        iv2 = _forward(d, clock, 75, 75, 150)
        d.switch("a.pick")
        d.on_interval_ready(iv1)
        d.on_interval_ready(iv2)
        clock.at(160)
        with patch.object(pp_bubble_diag.logger, "info"):
            stats = d.flush()
        self.assertAlmostEqual(stats["gap"]["b"], 18.0)
        self.assertAlmostEqual(stats["gap"]["a"], 4.0)
        want = {"b.rel": 10, "o.xfer": 2, "b.req": 8, "s.proxy": 1, "a.launch": 4}
        self.assertEqual(stats["gap_site"].keys(), want.keys())
        for k, v in want.items():
            self.assertAlmostEqual(stats["gap_site"][k], v, places=3, msg=k)
        self.assertAlmostEqual(stats["host_site"]["a.pick"], 85.0)
        self.assertAlmostEqual(sum(stats["gap"].values()), stats["gap_ms"], places=3)

    def test_one_line_per_window(self):
        d, clock = _diag()
        with patch.object(pp_bubble_diag.logger, "info") as log:
            for ms in range(0, 25_000, 100):
                clock.at(ms)
                d.begin_iteration()
        self.assertEqual(log.call_count, 2)


def _scheduler(first_rank=False):
    def method(name):
        return lambda *args, **kwargs: name

    sched = SimpleNamespace(
        pp_group=SimpleNamespace(
            rank_in_group=1, is_first_rank=first_rank, recv_object=method("object")
        ),
        pp_loop_size=4,
        mbs=[None] * 4,
        waiting_queue=[],
        chunked_req=None,
        enable_fpm=False,
        request_receiver=_Receiver(),
        tree_cache=SimpleNamespace(
            check_prefetch_progress=method("gate"),
            linker=SimpleNamespace(
                layer_done_counter=SimpleNamespace(
                    wait_until=method("wait"), finish=method("finish")
                )
            ),
        ),
        metrics_reporter=SimpleNamespace(
            forward_pass_device_timer=SimpleNamespace(_observer=None)
        ),
    )
    for name in (
        "_pp_ingest_requests",
        "process_prefill_chunk",
        "_process_hicache_events",
        "_pp_recv_pyobj_from_prev_stage",
        "_pp_recv_typed_dict",
        "_pp_commit_comm_work",
        "_pp_launch_batch",
        "_pp_prefill_output_d2h_sync",
        "process_bootstrapped_queue",
        "process_disagg_prefill_transfer_queue",
        "_pp_process_batch_result",
    ):
        setattr(sched, name, method(name))
    sched.get_new_batch_prefill = lambda batch: SimpleNamespace(batch_to_run=None)
    # Senders return their work list, as the real ones do.
    sched._pp_send_reqs_to_next_stage = lambda reqs: [object()]
    sched._pp_send_pyobj_to_next_stage = lambda data, async_send=False: [object()]
    sched._pp_pd_send_consensus_release_ids = lambda *args: ([object()], None)
    sched._pp_send_dict_to_next_stage = lambda tensors, **kwargs: [object()]
    # The transferred ids step receives inside itself, as the real one does.
    sched._pp_pd_get_prefill_transferred_ids = lambda: (
        sched._pp_recv_pyobj_from_prev_stage()
    )
    return sched


def _snapshot(sched):
    return {
        k: v if not isinstance(v, SimpleNamespace) else dict(vars(v))
        for k, v in vars(sched).items()
    }


class TestInstall(unittest.TestCase):
    def test_off_leaves_scheduler_unchanged(self):
        sched = _scheduler()
        before = _snapshot(sched)
        counter = dict(vars(sched.tree_cache.linker.layer_done_counter))
        with envs.SGLANG_PP_BUBBLE_DIAG.override(False):
            self.assertIsNone(pp_bubble_diag.install(sched))
        self.assertEqual(_snapshot(sched), before)
        self.assertEqual(vars(sched.tree_cache.linker.layer_done_counter), counter)
        self.assertIsNone(sched.metrics_reporter.forward_pass_device_timer._observer)

    def test_on_wraps_and_labels_result_waits(self):
        sched = _scheduler()
        with envs.SGLANG_PP_BUBBLE_DIAG.override(True):
            d = pp_bubble_diag.install(sched)
        self.assertIs(sched.metrics_reporter.forward_pass_device_timer._observer, d)
        self.assertEqual(sched._pp_launch_batch(), "_pp_launch_batch")
        self.assertEqual(d.n_launch, 1)
        self.assertEqual(sched.request_receiver.recv_requests(), "recv")
        self.assertTrue(sched.request_receiver.has_pending())
        self.assertEqual(
            sched.tree_cache.linker.layer_done_counter.wait_until(0), "wait"
        )
        seen = []
        orig = d.switch
        d.switch = lambda label: (seen.append(label), orig(label))[1]
        sched.mbs = [object(), None, object(), None]
        sched._pp_prefill_output_d2h_sync(None)
        sched.mbs = [object()] * 4
        sched._pp_prefill_output_d2h_sync(None)
        self.assertEqual(seen[0::2], ["c", "d"])
        sched._pp_ingest_requests()
        sched.get_new_batch_prefill(None)
        self.assertTrue(d._idle)
        self.assertEqual(d._l[-1], "f")

    def test_on_labels_each_call_site(self):
        sched = _scheduler()
        with envs.SGLANG_PP_BUBBLE_DIAG.override(True):
            d = pp_bubble_diag.install(sched)
        seen = []
        orig = d.switch
        d.switch = lambda label: (seen.append(label), orig(label))[1]

        def first_label(call):
            seen.clear()
            call()
            return seen[0]

        def nested_labels(call):
            seen.clear()
            call()
            return seen[:2]

        self.assertEqual(
            nested_labels(sched._pp_pd_get_prefill_transferred_ids),
            ["o.tid", "b.tid"],
        )
        self.assertEqual(first_label(sched._pp_recv_pyobj_from_prev_stage), "b.rel")
        self.assertEqual(
            first_label(lambda: sched._pp_recv_typed_dict(expected_kind="proxy")),
            "b.proxy",
        )
        self.assertEqual(
            first_label(lambda: sched._pp_recv_typed_dict("output")), "b.out"
        )
        self.assertEqual(
            first_label(lambda: sched.pp_group.recv_object(src=0)), "b.boot"
        )
        # recv_tensor_dict receives its metadata through recv_object: one site.
        d.switch("b.proxy")
        self.assertEqual(
            first_label(lambda: sched.pp_group.recv_object(src=0)), "b.proxy"
        )
        d.switch("o")
        self.assertEqual(first_label(sched.request_receiver.recv_requests), "b.req")
        self.assertEqual(
            first_label(lambda: sched.get_new_batch_prefill(None)), "a.pick"
        )
        self.assertEqual(first_label(sched._pp_launch_batch), "a.launch")
        self.assertEqual(first_label(sched.process_bootstrapped_queue), "o.boot")
        sends = {
            "s.req": sched._pp_send_reqs_to_next_stage([]),
            "s.tid": sched._pp_send_pyobj_to_next_stage({}, async_send=True),
            "s.rel": sched._pp_pd_send_consensus_release_ids([], 0, None, {})[0],
            "s.proxy": sched._pp_send_dict_to_next_stage({}, msg_type="proxy"),
            "s.out": sched._pp_send_dict_to_next_stage({}, msg_type="output"),
        }
        for site, work in sends.items():
            self.assertEqual(
                first_label(lambda: sched._pp_commit_comm_work(work)), site
            )
        self.assertEqual(
            first_label(lambda: sched._pp_commit_comm_work(work=[])), "s.other"
        )

    def test_other_threads_pass_through(self):
        import threading

        sched = _scheduler()
        with envs.SGLANG_PP_BUBBLE_DIAG.override(True):
            d = pp_bubble_diag.install(sched)
        n = len(d._t)
        th = threading.Thread(target=sched.tree_cache.check_prefetch_progress)
        th.start()
        th.join()
        self.assertEqual(len(d._t), n)


if __name__ == "__main__":
    unittest.main()
