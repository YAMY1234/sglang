"""PP consensus on the outcome of PD prefill KV transfers.

Each PP stage of a disaggregated prefill sends the KV of its own layers. A
client abort that lands after the first stage finished sending fails only the
later stages, so the stages must agree not only on which transfers concluded
but also on whether each one failed.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import sglang.srt.disaggregation.prefill as prefill_mod
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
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
        _pp_external_linker=lambda: None,
        disagg_free_at_transfer=False,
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


KEY = SchedulerPPMixin._pp_free_key


class _FreeStage(SimpleNamespace):
    """A PP stage with SGLANG_PP_PREFILL_FREE_AT_TRANSFER engaged."""

    _pp_free_key = KEY
    free_kv_at_transfer = SchedulerDisaggregationPrefillMixin.free_kv_at_transfer
    _wait_freed_in_transfer = (
        SchedulerDisaggregationPrefillMixin._wait_freed_in_transfer
    )


def _free_stage(rank, queue, succeeded, failed=(), prev=None, last=False):
    return _FreeStage(
        pp_group=SimpleNamespace(is_first_rank=rank == 0, is_last_rank=last),
        disagg_prefill_transfer_queue=queue,
        get_rids=lambda q, is_send, *groups: (list(succeeded), list(failed)),
        _pp_recv_pyobj_from_prev_stage=lambda: prev,
        _pp_external_linker=lambda: None,
        disagg_free_at_transfer=True,
        disagg_freed_in_transfer=[],
        free_at_transfer_stats=[0, 0, 0, 0.0, 0.0],
        tree_cache=object(),
    )


def _req(rid, **fields):
    req = dict(
        rid=rid,
        bootstrap_room=len(rid),
        kv=SimpleNamespace(holds_kv=True),
        pending_bootstrap=False,
        skip_radix_cache_insert=True,
        return_routed_experts=False,
    )
    req.update(fields)
    return SimpleNamespace(**req)


def _release():
    """release_kv_cache that only drops the request's KV, as the real one does."""

    def release(req, tree_cache, *, checkpoint):
        req.kv.holds_kv = False

    return mock.patch.object(prefill_mod, "release_kv_cache", side_effect=release)


class TestPPPrefillFreeAtTransfer(CustomTestCase):
    def test_first_stage_frees_its_own_concluded_sends_and_relays_the_pick(self):
        queue = [
            _req("a"),
            _req("b", kv=SimpleNamespace(holds_kv=False)),  # freed already
            _req("c", pending_bootstrap=True),
            _req("d", skip_radix_cache_insert=False),
            _req("e", return_routed_experts=True),
            _req("f"),
        ]
        stage = _free_stage(0, queue, succeeded=["a", "b", "c", "d", "e"], failed=["f"])
        with _release() as release:
            out = _consensus(stage)
            self.assertEqual(
                out,
                {"a": False, "b": False, "c": False, "d": False, "e": False,
                 "f": True, KEY: ["a"]},
            )
            release.assert_called_once_with(queue[0], stage.tree_cache, checkpoint=True)
            # Still awaiting the release consensus: not freed twice.
            self.assertEqual(_consensus(stage)[KEY], [])
            self.assertEqual(release.call_count, 1)
        self.assertEqual(stage.disagg_freed_in_transfer, [])

    def test_later_stage_frees_the_pick_while_its_own_send_still_runs(self):
        a, g = _req("a"), _req("g")
        stage = _free_stage(1, [a, g], succeeded=["a"], prev={"a": False, KEY: ["a", "g"]})
        with _release() as release:
            out = _consensus(stage)
        # The consensus is unchanged; the pick travels on to the next stage.
        self.assertEqual(out, {"a": False, KEY: ["a", "g"]})
        self.assertEqual(release.call_count, 2)
        self.assertEqual(stage.disagg_freed_in_transfer, [g])

    def test_last_stage_strips_the_pick_before_the_release_ring(self):
        a = _req("a")
        stage = _free_stage(3, [a], succeeded=["a"], prev={"a": False, KEY: ["a"]}, last=True)
        with _release():
            self.assertEqual(_consensus(stage), {"a": False})

    def test_freed_request_leaves_the_wait_list_once_its_own_send_concludes(self):
        g = _req("g", kv=SimpleNamespace(holds_kv=False))
        stage = _free_stage(1, [g], succeeded=["g"], prev={KEY: []})
        stage.disagg_freed_in_transfer = [g]
        with _release() as release:
            self.assertEqual(_consensus(stage), {KEY: []})
        release.assert_not_called()
        self.assertEqual(stage.disagg_freed_in_transfer, [])

    def test_void_variant_relays_the_pick_too(self):
        a = _req("a")
        stage = _free_stage(1, [a], succeeded=["a"], prev={"a": False, KEY: ["a"]})
        stage.disagg_void_rids = set()
        with _release():
            out = SchedulerPPMixin._pp_pd_get_prefill_transferred_ids_void(stage)
        self.assertEqual(out, {"a": False, KEY: ["a"]})

    def test_reuse_of_freed_pages_waits_for_this_stages_own_sends(self):
        polls = iter([KVPoll.Transferring, KVPoll.Transferring, KVPoll.Success])
        g = _req("g", disagg_kv_sender=SimpleNamespace(poll=lambda: next(polls)))
        stage = _free_stage(1, [], succeeded=[])
        stage.disagg_freed_in_transfer = [g]
        with mock.patch.object(prefill_mod.time, "sleep") as sleep:
            stage._wait_freed_in_transfer()
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(stage.disagg_freed_in_transfer, [])
        self.assertEqual(stage.free_at_transfer_stats[2], 1)

    def _init(self, pp_rank, tp_size=1):
        alloc = object.__new__(PagedTokenToKVPoolAllocator)
        alloc.need_sort = True
        alloc.staged_pages = []
        stage = SimpleNamespace(
            token_to_kv_pool_allocator=alloc,
            transfer_backend=TransferBackend.MOONCAKE,
            enable_staging=False,
            enable_hierarchical_cache=False,
            tree_cache=SimpleNamespace(supports_mamba=lambda: False),
            pp_group=SimpleNamespace(is_first_rank=pp_rank == 0),
            _wait_freed_in_transfer=mock.MagicMock(),
        )
        parallel = SimpleNamespace(pp_size=4, tp_size=tp_size, pp_rank=pp_rank)
        with mock.patch.object(prefill_mod, "get_parallel", return_value=parallel):
            SchedulerDisaggregationPrefillMixin.init_free_at_transfer(stage)
        return stage, alloc

    def test_later_stage_merges_staged_pages_only_after_its_sends(self):
        stage, alloc = self._init(pp_rank=1)
        self.assertTrue(stage.disagg_free_at_transfer)
        alloc.merge_and_sort_free()
        stage._wait_freed_in_transfer.assert_not_called()
        stage.disagg_freed_in_transfer = [_req("g")]
        alloc.merge_and_sort_free()
        stage._wait_freed_in_transfer.assert_called_once_with()

    def test_first_stage_keeps_the_allocator_as_is(self):
        _, alloc = self._init(pp_rank=0)
        self.assertNotIn("merge_and_sort_free", vars(alloc))

    def test_refused_outside_its_scope(self):
        with self.assertRaisesRegex(ValueError, "TP1"):
            self._init(pp_rank=1, tp_size=2)

    def _requeue(self, *, switch, holds_kv):
        sched = mock.MagicMock(disagg_free_at_transfer=switch)
        req = mock.MagicMock(skip_radix_cache_insert=True, prefill_attempt_count=0)
        req.kv.holds_kv = holds_kv
        disagg = SimpleNamespace(
            optimistic_prefill_attempts=3,
            disaggregation_decode_allocation_policy="prefill_complete",
        )
        with mock.patch.object(prefill_mod, "release_kv_cache") as release, \
                mock.patch.object(prefill_mod, "checkpoint_kv_cache") as checkpoint, \
                mock.patch.object(prefill_mod, "get_disagg", return_value=disagg):
            SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                sched, req, mock.MagicMock()
            )
        return sched, req, release, checkpoint

    def test_requeue_of_a_freed_request_releases_nothing_again(self):
        _, _, release, checkpoint = self._requeue(switch=True, holds_kv=False)
        release.assert_not_called()
        checkpoint.assert_not_called()

    def test_requeue_releases_as_before_otherwise(self):
        for switch in (False, True):
            sched, req, release, checkpoint = self._requeue(switch=switch, holds_kv=True)
            release.assert_called_once_with(req, sched.tree_cache, checkpoint=False)
            checkpoint.assert_called_once_with(req, sched.tree_cache)


if __name__ == "__main__":
    unittest.main()
