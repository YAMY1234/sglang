import unittest
from collections import defaultdict, deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class FakeStream:
    def __init__(self, stream_id):
        self.cuda_stream = stream_id


class FakeEvent:
    def __init__(self):
        self.recorded_stream = None

    def record(self, stream):
        self.recorded_stream = stream


def _make_scheduler(**attrs):
    scheduler = object.__new__(SchedulerPPMixin)
    scheduler.__dict__.update(attrs)
    return scheduler


class TestPPCommOverlap(CustomTestCase):
    def test_graph_proxy_send_records_forward_reuse_fence(self):
        comm_stream = FakeStream(4)
        work = Mock()
        works = [SimpleNamespace(work=work)]
        scheduler = _make_scheduler(
            pp_comm_stream=comm_stream,
            pp_comm_stream_ctx=nullcontext(),
            pp_send_done_event=None,
            device_module=SimpleNamespace(Event=FakeEvent),
        )

        scheduler._pp_commit_comm_work(works, fence_next_forward=True)

        work.wait.assert_called_once_with()
        self.assertEqual(works, [])
        self.assertIs(scheduler.pp_send_done_event.recorded_stream, comm_stream)

    def test_no_fence_event_without_comm_stream(self):
        scheduler = _make_scheduler(
            pp_comm_stream=None,
            pp_comm_stream_ctx=nullcontext(),
            pp_send_done_event=None,
        )

        scheduler._pp_commit_comm_work([SimpleNamespace(work=Mock())], True)

        self.assertIsNone(scheduler.pp_send_done_event)

    def test_forward_waits_for_graph_send_and_proxy_receive(self):
        schedule_stream = FakeStream(1)
        send_done_event = object()
        recv_event = object()
        forward_stream = Mock()
        scheduler = _make_scheduler(
            schedule_stream=schedule_stream,
            forward_stream=forward_stream,
            pp_send_done_event=send_done_event,
            pp_proxy_recv_event=recv_event,
        )

        scheduler._pp_wait_forward_dependencies()

        forward_stream.wait_stream.assert_called_once_with(schedule_stream)
        self.assertEqual(
            forward_stream.wait_event.call_args_list,
            [call(send_done_event), call(recv_event)],
        )
        self.assertIsNone(scheduler.pp_send_done_event)
        self.assertIsNone(scheduler.pp_proxy_recv_event)

    def test_inbox_returns_original_receive_event(self):
        recv_event = object()
        tensor_dict = {"__msg_type__": "output", "value": torch.arange(2)}
        scheduler = _make_scheduler(
            _pp_tensor_dict_inbox=defaultdict(
                deque, {"output": deque([(tensor_dict, recv_event)])}
            ),
        )

        received, event = scheduler._pp_recv_typed_dict("output")

        self.assertIs(received, tensor_dict)
        self.assertIs(event, recv_event)


class _StopLoop(Exception):
    pass


class TestPPProxyRecvAfterForward(CustomTestCase):
    """SGLANG_OPT_PP_PROXY_RECV_AFTER_FORWARD (needs SGLANG_PP_COMM_OVERLAP)."""

    def _recv_order(self, after_forward, launch_event, inbox=None):
        log = []

        class _CommStream:
            def __enter__(self):
                log.append("enter comm stream")

            def __exit__(self, *exc):
                log.append("exit comm stream")

        stream = SimpleNamespace(wait_event=lambda event: log.append(("wait", event)))
        scheduler = _make_scheduler(
            pp_group=SimpleNamespace(is_first_rank=False),
            attn_tp_group=None,
            _pp_proxy_recv_after_forward=after_forward,
            _pp_tensor_dict_inbox=inbox if inbox is not None else defaultdict(deque),
            launch_event=launch_event,
            pp_comm_stream_ctx=_CommStream(),
            device_module=SimpleNamespace(current_stream=lambda: stream),
        )

        def recv(expected_kind, all_gather_group):
            log.append(("recv", expected_kind))
            return {"hidden_states": torch.zeros(1)}, "recv done"

        scheduler._pp_recv_typed_dict = recv
        scheduler._pp_recv_proxy_tensors()
        return log

    def test_proxy_receive_is_posted_after_the_forward_in_flight(self):
        forward = object()
        self.assertEqual(
            self._recv_order(True, forward),
            [
                "enter comm stream",
                ("wait", forward),
                "exit comm stream",
                ("recv", "proxy"),
            ],
        )
        # Off, or no forward launched yet: the stock receive.
        self.assertEqual(self._recv_order(False, forward), [("recv", "proxy")])
        self.assertEqual(self._recv_order(True, None), [("recv", "proxy")])

    def test_stashed_proxy_posts_no_receive_and_no_wait(self):
        stashed = defaultdict(deque, {"proxy": deque([({}, None)])})
        self.assertEqual(
            self._recv_order(True, object(), inbox=stashed), [("recv", "proxy")]
        )

    def test_only_the_pd_prefill_loop_with_comm_overlap_turns_it_on(self):
        def stop():
            raise _StopLoop()

        for switch, comm_stream, first_rank, on in (
            (True, object(), False, True),
            (False, object(), False, False),
            (True, None, False, False),
            (True, object(), True, False),
        ):
            overlap = comm_stream is not None
            with self.subTest(switch=switch, overlap=overlap, first_rank=first_rank):
                scheduler = _make_scheduler(
                    pp_group=SimpleNamespace(is_first_rank=first_rank),
                    pp_comm_stream=comm_stream,
                    pp_loop_size=1,
                    # What init_pp_loop_state sets for every PP loop.
                    _pp_proxy_recv_after_forward=False,
                    init_pp_loop_state=lambda: None,
                    _pp_init_pd_async_options=lambda: None,
                    increment_scheduler_iterations=stop,
                )
                with (
                    envs.SGLANG_OPT_PP_PROXY_RECV_AFTER_FORWARD.override(switch),
                    envs.SGLANG_OPT_DISAGG_PP_PREFILL_EARLY_FINISH.override(False),
                    self.assertRaises(_StopLoop),
                ):
                    scheduler.event_loop_pp_disagg_prefill()
                self.assertEqual(scheduler._pp_proxy_recv_after_forward, on)

    def test_default_is_off(self):
        self.assertFalse(envs.SGLANG_OPT_PP_PROXY_RECV_AFTER_FORWARD.get())


if __name__ == "__main__":
    unittest.main()
