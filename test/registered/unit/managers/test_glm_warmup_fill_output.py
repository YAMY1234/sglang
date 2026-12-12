import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.srt.managers.warmup_fill_output import GLMWarmupOutput
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestGLMWarmupOutput(unittest.TestCase):
    def setUp(self):
        # Use the deployed PP partition and index schedule with small H and V.
        self.config = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            num_hidden_layers=78,
            hidden_size=8,
            vocab_size=13,
            index_topk=4,
            indexer_types=[
                "full" if i <= 2 or (i - 2) % 4 == 0 else "shared" for i in range(78)
            ],
        )
        self.parallel = SimpleNamespace(tp_size=1, dp_size=1)
        self.enterContext(
            patch(
                "sglang.srt.managers.warmup_fill_output.get_parallel",
                return_value=self.parallel,
            )
        )
        self.batch = SimpleNamespace(
            input_ids=torch.arange(5),
            batch_size=2,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            mm_input_embeds=None,
        )

    def runner(self, rank):
        return SimpleNamespace(
            model=SimpleNamespace(
                config=self.config,
                end_layer=(18, 39, 60, 78)[rank],
                capture_aux_hidden_states=False,
            ),
            dtype=torch.bfloat16,
            pp_group=SimpleNamespace(
                world_size=4, is_last_rank=rank == 3, rank_in_group=rank
            ),
            attn_backend=SimpleNamespace(set_dsa_prefill_impl=Mock(), use_mha=False),
        )

    def test_intermediate_sparse_and_dense_layouts(self):
        for rank in range(3):
            runner = self.runner(rank)
            declaration = GLMWarmupOutput(runner)
            for dense in (False, True):
                with self.subTest(rank=rank, dense=dense):
                    # A skipped forward must refresh the current batch's choice.
                    backend = runner.attn_backend
                    backend.use_mha = not dense
                    backend.set_dsa_prefill_impl.side_effect = (
                        lambda batch, backend=backend, dense=dense: setattr(
                            backend, "use_mha", dense
                        )
                    )
                    result = declaration.make(self.batch)
                    fields = result.logits_output.tensors
                    keys = {"hidden_states", "residual"}
                    if rank in (1, 2) and not dense:
                        keys.add("topk_indices")
                        self.assertEqual(fields["topk_indices"].shape, (5, 4))
                        self.assertEqual(fields["topk_indices"].dtype, torch.int32)
                    self.assertEqual(set(fields), keys)
                    self.assertFalse(result.can_run_graph)
                    for key in ("hidden_states", "residual"):
                        self.assertEqual(fields[key].shape, (5, 8))
                        self.assertEqual(fields[key].dtype, torch.bfloat16)
                    for tensor in fields.values():
                        self.assertEqual(tensor.count_nonzero().item(), 0)
                    if rank:
                        backend.set_dsa_prefill_impl.assert_called_with(self.batch)

    def test_last_stage_logits_and_eagle_hidden(self):
        declaration = GLMWarmupOutput(self.runner(3), token=7)
        for mode in CaptureHiddenMode:
            with self.subTest(mode=mode):
                self.batch.capture_hidden_mode = mode
                result = declaration.make(self.batch)
                out = result.logits_output
                self.assertFalse(result.can_run_graph)
                self.assertEqual(out.next_token_logits.shape, (2, 13))
                self.assertEqual(out.next_token_logits.dtype, torch.float32)
                self.assertEqual(out.next_token_logits.argmax(dim=-1).tolist(), [7, 7])
                self.assertIsNone(out.last_hidden_states)
                if mode is CaptureHiddenMode.NULL:
                    self.assertIsNone(out.hidden_states)
                else:
                    rows = 5 if mode is CaptureHiddenMode.FULL else 2
                    self.assertEqual(out.hidden_states.shape, (rows, 8))
                    self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
                    self.assertEqual(out.hidden_states.count_nonzero().item(), 0)

    def test_reject_unknown_capture_and_parallel_layouts_at_boot(self):
        runner = self.runner(3)
        runner.model.capture_aux_hidden_states = True
        with self.assertRaises(ValueError):
            GLMWarmupOutput(runner)
        self.parallel.tp_size = 2
        with self.assertRaises(ValueError):
            GLMWarmupOutput(self.runner(1))


if __name__ == "__main__":
    unittest.main()
