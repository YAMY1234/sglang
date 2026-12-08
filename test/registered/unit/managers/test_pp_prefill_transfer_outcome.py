"""PP consensus on the outcome of PD prefill KV transfers.

Each PP stage of a disaggregated prefill sends the KV of its own layers. A
client abort that lands after the first stage finished sending fails only the
later stages, so the stages must agree not only on which transfers concluded
but also on whether each one failed.
"""

import copy
import datetime
import inspect
import os
import pickle
import tempfile
import traceback
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.distributed import communication_op
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_pp_mixin import (
    PPHiCacheCounts,
    PPPrefetchVerdicts,
    SchedulerPPMixin,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    PPPrefetchConsensus,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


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


class TestPPLinkerPrefetchRound(CustomTestCase):
    def _linker_stage(self, rank, enabled, prev=None, rid="r"):
        rounds = []

        def round_(upstream, shutting_down):
            rounds.append((upstream, shutting_down))
            return ("round", rank)

        stage = _stage(rank == 0, succeeded=[rid], failed=[], prev=prev)
        stage.gracefully_exit = rank == 1
        linker = SimpleNamespace(pp_prefetch_round=round_)
        stage._pp_prefetch_linker = lambda: linker if enabled else None
        return stage, rounds

    def test_a_request_id_never_collides_with_the_prefetch_round(self):
        """Any rid, the old reserved key included, keeps its own outcome; the
        prefetch round rides beside the rids, never as one of them."""
        for enabled in (False, True):
            for rid in ("__pp_linker_prefetch__", "r"):
                with self.subTest(enabled=enabled, rid=rid):
                    stage0, rounds0 = self._linker_stage(0, enabled, rid=rid)
                    payload = _consensus(stage0)
                    stage1, rounds1 = self._linker_stage(
                        1, enabled, prev=pickle.loads(pickle.dumps(payload)), rid=rid
                    )
                    result = _consensus(stage1)
                    self.assertEqual(result, {rid: False})
                    self.assertIs(result.get(rid), False)
                    if enabled:
                        # Each stage tells the round whether it is shutting down.
                        self.assertEqual(
                            (rounds0, rounds1),
                            ([(None, False)], [(("round", 0), True)]),
                        )
                        self.assertEqual(result.prefetch, ("round", 1))
                    else:
                        # Linker off: the plain dict the base code returns.
                        self.assertIs(type(payload), dict)
                        self.assertIs(type(result), dict)

    def test_the_round_survives_the_ring_and_the_lag_mark_copy(self):
        consensus = PPPrefetchConsensus({"r": False}, (1, {}, [], [(1, "v")]))
        for moved in (pickle.loads(pickle.dumps(consensus)), copy.copy(consensus)):
            self.assertEqual(moved, {"r": False})
            self.assertEqual(moved.prefetch, (1, {}, [], [(1, "v")]))

    def test_the_loop_hands_the_linker_its_scheduler_before_any_request(self):
        """The PD prefill PP loop gives the linker's stall supervisor this
        scheduler (whose gracefully_exit it reads) before it takes in the
        first request, which can post the first prefetch."""
        loop = inspect.getsource(Scheduler.event_loop_pp_disagg_prefill)
        handover = "linker.pp_scheduler = self\n"
        self.assertEqual(loop.count(handover), 1)
        self.assertLess(loop.index(handover), loop.index("while True:"))
        self.assertLess(loop.index(handover), loop.index("self._pp_ingest_requests()"))

    def test_stage0_takes_the_votes_at_the_release_before_the_transfer_release(self):
        loop = inspect.getsource(Scheduler.event_loop_pp_disagg_prefill)
        hook = "self._pp_take_linker_votes(next_release_rids)\n"
        release = "self.process_disagg_prefill_transfer_queue(next_release_rids)"
        self.assertEqual(loop.count(hook), 1)
        self.assertLess(loop.index(hook), loop.index(release))
        self.assertFalse(hasattr(Scheduler, "_pp_finish_linker_prefetches"))

        prefetch = (3, {}, [], [(1, "vote")])
        for first, enabled, load_mode, expected in (
            (True, True, "prefetch", [prefetch]),
            (False, True, "prefetch", []),
            (True, True, "layer_wise", []),
            (True, False, "prefetch", []),
        ):
            taken = []
            linker = SimpleNamespace(
                load_mode=load_mode, pp_take_ring_votes=taken.append
            )
            stage = SimpleNamespace(
                enable_unified_cache_external_linker=enabled,
                tree_cache=SimpleNamespace(linker=linker if enabled else None),
                pp_group=SimpleNamespace(is_first_rank=first),
            )
            stage._pp_prefetch_linker = lambda stage=stage: (
                SchedulerPPMixin._pp_prefetch_linker(stage)
            )
            release = PPPrefetchConsensus({"r": False}, prefetch) if enabled else {}
            SchedulerPPMixin._pp_take_linker_votes(stage, release)
            self.assertEqual(taken, expected)


class _RoundStage(SchedulerPPMixin):
    """A PD prefill PP stage with only what the consensus, release and their
    transport read; its linker records the rounds and votes it gets."""

    def __init__(self, stage, rids):
        self.world_group = SimpleNamespace(cpu_group=torch.distributed.group.WORLD)
        self.pp_group = SimpleNamespace(
            is_first_rank=stage == 0, is_last_rank=stage == 1
        )
        self.enable_unified_cache_external_linker = True
        self.disagg_prefill_transfer_queue = []
        self.gracefully_exit = False
        self._pp_lagged_drain = False
        self.rids, self.upstream, self.taken = rids, [], []
        self.tree_cache = SimpleNamespace(
            linker=SimpleNamespace(
                load_mode="prefetch",
                pp_prefetch_round=self._round,
                pp_carry_votes=lambda consensus, released: consensus,
                pp_take_ring_votes=self.taken.append,
            )
        )

    def get_rids(self, queue, is_send, *groups):
        return list(self.rids), []

    def _round(self, upstream, shutting_down):
        self.upstream.append(upstream)
        return (
            (len(self.upstream), {}, [], [(0, "vote")])
            if upstream is None
            else upstream
        )


def _pp2_attn_tp2_rounds(rank, init_file):
    """Rank of PP2 x attention TP2 on CPU gloo: the transfer consensus to stage
    1 and the release consensus back to stage 0, with no rid concluded and
    with one, over the real point_to_point_pyobj and the real broadcast_pyobj
    under attn_cp_tp_broadcast_pyobj (its two group lookups stand in for the
    parallel state, over real gloo subgroups)."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=4,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        groups = [torch.distributed.new_group(ranks) for ranks in ([0, 1], [2, 3])]
        stage, tp = divmod(rank, 2)
        attn_tp = SimpleNamespace(
            world_size=2,
            rank_in_group=tp,
            rank=rank,
            ranks=[2 * stage, 2 * stage + 1],
            cpu_group=groups[stage],
        )
        attn_cp = SimpleNamespace(
            world_size=1, rank_in_group=0, rank=rank, ranks=[rank]
        )
        with (
            published_topology(
                role="scheduler",
                ranks={"world_rank": rank, "dp_rank": 0},
                tp_size=2,
                pp_size=2,
            ),
            patch.object(communication_op, "get_attn_tp_group", return_value=attn_tp),
            patch.object(communication_op, "get_attn_cp_group", return_value=attn_cp),
        ):
            for number, rids in enumerate(([], ["r"], []), start=1):
                node = _RoundStage(stage, rids)
                node.upstream = [None] * (number - 1)  # this round's number
                expected = dict.fromkeys(rids, False)
                prefetch = (number, {}, [], [(0, "vote")])
                consensus = SchedulerPPMixin._pp_pd_get_prefill_transferred_ids(node)
                assert type(consensus) is PPPrefetchConsensus, (rank, consensus)
                assert consensus == expected and consensus.prefetch == prefetch
                if stage == 0:
                    for work in node._pp_send_pyobj_to_next_stage(
                        consensus, async_send=True
                    ):
                        work.work.wait()
                    release = node._pp_recv_pyobj_from_prev_stage()
                    SchedulerPPMixin._pp_take_linker_votes(node, release)
                    assert type(release) is PPPrefetchConsensus, (rank, release)
                    assert release == expected and node.taken == [prefetch]
                else:
                    assert node.upstream[-1] == prefetch, (rank, node.upstream)
                    works, _ = SchedulerPPMixin._pp_pd_send_consensus_release_ids(
                        node, [object()], 0, None, consensus
                    )
                    for work in works:
                        work.work.wait()
                # A plain empty list still travels as size 0 and arrives as [].
                if stage == 0:
                    for work in node._pp_send_pyobj_to_next_stage([], async_send=True):
                        work.work.wait()
                else:
                    assert node._pp_recv_pyobj_from_prev_stage() == []
    except BaseException:
        # The first rank to fail takes its peers down; keep its own error.
        with open(f"{init_file}.rank{rank}", "w") as error:
            error.write(traceback.format_exc())
        raise
    finally:
        torch.distributed.destroy_process_group()


class TestPPConsensusOverRealTransport(CustomTestCase):
    def test_every_round_reaches_every_stage_and_attention_rank(self):
        """The prefetch round rides every transfer and release consensus, also
        one with no rid (an empty PPPrefetchConsensus, which the transport's
        size-0 shortcut for an empty list used to turn into []), to both
        attention TP ranks of the receiving stage."""
        with tempfile.TemporaryDirectory() as tmp:
            init = os.path.join(tmp, "init")
            try:
                torch.multiprocessing.spawn(
                    _pp2_attn_tp2_rounds, args=(init,), nprocs=4
                )
            except torch.multiprocessing.ProcessRaisedException:
                errors = {
                    rank: open(f"{init}.rank{rank}").read().splitlines()[-1]
                    for rank in range(4)
                    if os.path.exists(f"{init}.rank{rank}")
                }
                raise AssertionError(f"ranks failed: {errors}")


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
