"""SGLANG_MAMBA_TRACK_FORK_AND_END: keep a mamba state at the fork point and
at the prompt end.

An extend donates one state. When the matched K/V runs past the last cached
state, the fork point lies inside the extend and the tracker donates the fork
state instead of the prompt end's, so the request's next turn recomputes the
tail. Cutting the final chunk at the fork makes the fork state a chunk-end
donation (stash_chunked_request -> checkpoint_kv_cache) and leaves the prompt
end to the last chunk.
"""

import os
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import (
    mamba_fork_cut_len,
    mamba_fork_cut_min_tail,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import (
    ServerArgs,
    set_global_server_args_for_scheduler,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CHUNK = 64
SWITCH = "SGLANG_MAMBA_TRACK_FORK_AND_END"


def _track_seqlen(*, prefix_len: int, extend_end: int, fork) -> int | None:
    """The depth one extend donates through the tracker, or None."""
    server_args = ServerArgs(model_path="dummy", page_size=CHUNK)
    server_args._mamba_cache_chunk_size = CHUNK
    set_global_server_args_for_scheduler(server_args)

    sampling_params = SamplingParams(max_new_tokens=1)
    sampling_params.normalize(None)
    req = Req(
        rid="req",
        origin_input_text="",
        origin_input_ids=array("q", [1] * extend_end),
        sampling_params=sampling_params,
        vocab_size=128,
    )
    req.prefix_len = prefix_len
    req.extend_end = extend_end
    req.kv.mamba_next_track_idx = 0
    req.mamba_branching_seqlen = fork

    batch = ScheduleBatch(reqs=[req])
    batch.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(mamba_chunk_size=CHUNK)
    )
    batch.tree_cache = SimpleNamespace(page_size=CHUNK)
    batch.req_to_token_pool = MagicMock()
    batch.req_to_token_pool.get_mamba_ping_pong_other_idx.return_value = 1

    with patch(
        "sglang.srt.managers.schedule_batch.get_parallel",
        return_value=SimpleNamespace(dcp_enabled=False),
    ):
        entry = batch._mamba_radix_cache_v2_req_prepare_for_extend(req)
    return req.kv.mamba_last_track_seqlen if entry.track_mask else None


class TestForkCutLen(unittest.TestCase):
    def _cut(self, fork, prefix_len=4096, extend_len=4904, prompt_len=9000):
        return mamba_fork_cut_len(fork, prefix_len, extend_len, prompt_len, CHUNK, 256)

    def test_the_final_chunk_stops_at_the_fork(self):
        self.assertEqual(self._cut(6016), 1920)

    def test_no_fork_inside_the_extend_leaves_it(self):
        for fork in (None, 4096, 1024, 9000, 12800):
            with self.subTest(fork=fork):
                self.assertIsNone(self._cut(fork))

    def test_a_tail_below_the_minimum_is_not_worth_a_round(self):
        self.assertIsNone(self._cut(8768))
        self.assertEqual(self._cut(8704), 4608)

    def test_a_non_final_chunk_is_left_alone(self):
        self.assertIsNone(self._cut(6016, extend_len=4096))

    def test_an_off_grid_cut_would_donate_nothing(self):
        self.assertIsNone(self._cut(6000))
        self.assertIsNone(self._cut(6016, prefix_len=4100, extend_len=4900))

    def test_a_zero_minimum_means_the_switch_is_off(self):
        self.assertIsNone(mamba_fork_cut_len(6016, 4096, 4904, 9000, CHUNK, 0))


class TestTrackerDonatesBothDepths(unittest.TestCase):
    """The tracker is unchanged; only the chunk boundaries move."""

    def test_one_extend_over_the_fork_donates_only_the_fork(self):
        self.assertEqual(_track_seqlen(prefix_len=4096, extend_end=9000, fork=6016), 6016)

    def test_chunk_a_ends_at_the_fork_and_donates_it(self):
        self.assertEqual(_track_seqlen(prefix_len=4096, extend_end=6016, fork=6016), 6016)

    def test_chunk_b_donates_the_prompt_end(self):
        self.assertEqual(_track_seqlen(prefix_len=6016, extend_end=9000, fork=6016), 8960)


class TestSwitch(unittest.TestCase):
    def setUp(self):
        mamba_fork_cut_min_tail.cache_clear()
        self.addCleanup(mamba_fork_cut_min_tail.cache_clear)

    def _resolve(self, env, *, strategy="extra_buffer_lazy", dcp_size=1):
        with (
            patch.dict(os.environ, env, clear=False),
            get_context().override_server_args(
                disable_radix_cache=False,
                mamba_radix_cache_strategy=strategy,
                dcp_size=dcp_size,
                _mamba_cache_chunk_size=CHUNK,
            ),
        ):
            mamba_fork_cut_min_tail.cache_clear()
            return mamba_fork_cut_min_tail()

    def test_off_by_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(SWITCH, None)
            self.assertEqual(mamba_fork_cut_min_tail(), 0)

    def test_on_with_the_extra_buffer(self):
        self.assertEqual(self._resolve({SWITCH: "1"}), 256)
        self.assertEqual(
            self._resolve({SWITCH: "1", f"{SWITCH}_MIN_TAIL": "1024"}), 1024
        )

    def test_dcp_and_no_buffer_stay_uncut(self):
        self.assertEqual(self._resolve({SWITCH: "1"}, dcp_size=2), 0)
        self.assertEqual(self._resolve({SWITCH: "1"}, strategy="no_buffer"), 0)


if __name__ == "__main__":
    unittest.main()
