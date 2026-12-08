"""PP consensus on the outcome of PD prefill KV transfers.

Each PP stage of a disaggregated prefill sends the KV of its own layers. A
client abort that lands after the first stage finished sending fails only the
later stages, so the stages must agree not only on which transfers concluded
but also on whether each one failed.
"""

import inspect
import unittest
from collections import deque
from types import SimpleNamespace

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_pp_mixin import (
    PPHiCacheCounts,
    PPPrefetchVerdicts,
    SchedulerPPMixin,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    PP_LINKER_PREFETCH_KEY,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _stage(first_rank: bool, succeeded, failed, prev=None):
    """A PP stage whose own senders report `succeeded` / `failed` rids."""
    return SimpleNamespace(
        pp_group=SimpleNamespace(is_first_rank=first_rank),
        disagg_prefill_transfer_queue=[],
        get_rids=lambda queue, is_send, *groups: (list(succeeded), list(failed)),
        _pp_recv_pyobj_from_prev_stage=lambda: prev,
        _pp_prefetch_linker=lambda: None,
    )


def _consensus(stage):
    return SchedulerPPMixin._pp_pd_get_prefill_transferred_ids(stage)


class TestPPPrefillTransferOutcomeConsensus(CustomTestCase):
    def test_first_stage_reports_its_own_outcomes(self):
        stage = _stage(first_rank=True, succeeded=["a"], failed=["b"])
        self.assertEqual(_consensus(stage), {"a": False, "b": True})

    def test_failure_on_any_stage_fails_the_transfer_on_every_stage(self):
        # Stage 0 finished sending before the abort; stage 1 had not.
        stage1 = _stage(
            first_rank=False,
            succeeded=["c"],
            failed=["r"],
            prev={"r": False, "c": False},
        )
        self.assertEqual(_consensus(stage1), {"r": True, "c": False})
        # The failure is carried on even where this stage itself succeeded.
        stage2 = _stage(first_rank=False, succeeded=["r"], failed=[], prev={"r": True})
        self.assertEqual(_consensus(stage2), {"r": True})

    def test_only_transfers_concluded_on_every_stage_are_released(self):
        # "a" has not concluded on the previous stages yet.
        stage = _stage(
            first_rank=False, succeeded=["a", "b"], failed=[], prev={"b": False}
        )
        self.assertEqual(_consensus(stage), {"b": False})

    def test_unconcluded_on_this_stage_is_held_back(self):
        # The previous stages concluded "a", this stage's sender is still transferring.
        stage = _stage(first_rank=False, succeeded=[], failed=[], prev={"a": True})
        self.assertEqual(_consensus(stage), {})


class TestPPLinkerPrefetchReleaseHook(CustomTestCase):
    def test_release_hook_runs_before_the_transfer_release_on_a_fake_stage(self):
        loop = inspect.getsource(Scheduler.event_loop_pp_disagg_prefill)
        hook = "self._pp_finish_linker_prefetches(next_release_rids)\n"
        release = "self.process_disagg_prefill_transfer_queue(next_release_rids)"
        self.assertEqual(loop.count(hook), 1)
        self.assertLess(loop.index(hook), loop.index(release))
        self.assertTrue(callable(Scheduler._pp_finish_linker_prefetches))

        finished = []
        for enabled, load_mode, release_rids, expected in (
            (
                True,
                "prefetch",
                {"r": False, PP_LINKER_PREFETCH_KEY: ([], {0: ("r", 1)})},
                [([], {0: ("r", 1)})],
            ),
            (True, "prefetch", {"r": False}, [None]),
            (True, "layer_wise", {PP_LINKER_PREFETCH_KEY: ([], {})}, []),
            (False, "prefetch", {}, []),
        ):
            finished.clear()
            linker = SimpleNamespace(
                load_mode=load_mode, finish_pp_prefetches=finished.append
            )
            stage = SimpleNamespace(
                enable_unified_cache_external_linker=enabled,
                tree_cache=SimpleNamespace(linker=linker if enabled else None),
            )
            stage._pp_prefetch_linker = lambda stage=stage: (
                SchedulerPPMixin._pp_prefetch_linker(stage)
            )
            SchedulerPPMixin._pp_finish_linker_prefetches(stage, release_rids)
            self.assertEqual(finished, expected)


class _OtherRelayObject:
    """An object another layer appends to the request relay (atrium's Verdicts)."""


class TestPPRelayExtras(CustomTestCase):
    def test_relay_extras_leave_other_relay_objects_in_place(self):
        cache = SimpleNamespace(pp_counts_in=[], pp_verdicts_in=deque())
        stage = SimpleNamespace(tree_cache=cache)
        other = _OtherRelayObject()
        received = ["r0", other, PPHiCacheCounts([[1, 2]]), PPPrefetchVerdicts([1, 0])]
        kept = SchedulerPPMixin._pp_take_relay_extras(stage, received + ["r1"])
        self.assertEqual(kept, ["r0", other, "r1"])
        self.assertEqual(
            (cache.pp_counts_in, list(cache.pp_verdicts_in)), ([[1, 2]], [1, 0])
        )


if __name__ == "__main__":
    unittest.main()
