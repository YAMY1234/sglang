"""PP's shallow tensor splitter leaves per-request rows in pickled metadata."""

import pickle
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.distributed.parallel_state import _split_tensor_dict
from sglang.srt.managers import utils as managers_utils
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class CudaRow:
    """A CPU-only stand-in that fails if a device row reaches pickle."""

    is_cuda = True

    def __init__(self, host):
        self.host = host
        self.copies = 0

    def cpu(self):
        self.copies += 1
        return self.host

    def __reduce_ex__(self, protocol):
        raise AssertionError("CUDA logprob row reached pickled PP metadata")


def make_result(**rows):
    logits_output = SimpleNamespace(
        next_token_logprobs=torch.tensor([-0.5, -0.25]),
        next_token_top_logprobs_val=None,
        next_token_top_logprobs_idx=None,
        next_token_token_ids_logprobs_val=None,
        next_token_token_ids_logprobs_idx=None,
        sampling_mask_output=None,
        input_token_logprobs=None,
        input_top_logprobs_val=None,
        input_top_logprobs_idx=None,
        input_token_ids_logprobs_val=None,
        input_token_ids_logprobs_idx=None,
        finalize_input_logprobs=Mock(),
    )
    logits_output.__dict__.update(rows)
    return SimpleNamespace(
        logits_output=logits_output,
        extend_input_len_per_req=[3, 5],
        extend_logprob_start_len_per_req=[2, 4],
    )


class TestPPOutputLogprobs(unittest.TestCase):
    def test_cuda_rows_are_cpu_before_metadata_is_pickled(self):
        # Adapted from #52196's metadata/pickle regression. The original CUDA
        # rows must never be serialized, even though the splitter is shallow.
        rows = {
            "next_token_top_logprobs_val": [[-0.5], [-0.25]],
            "next_token_top_logprobs_idx": [[7], [1]],
            "next_token_token_ids_logprobs_val": [[-3.0], [-5.0]],
            "next_token_token_ids_logprobs_idx": [[5], [6]],
        }
        device_rows = {
            name: [CudaRow(torch.tensor(row)) for row in values]
            for name, values in rows.items()
        }
        result = make_result(**device_rows)
        is_tensor = torch.is_tensor
        with patch.object(
            managers_utils.torch,
            "is_tensor",
            side_effect=lambda value: isinstance(value, CudaRow) or is_tensor(value),
        ):
            message = managers_utils.get_logprob_dict_from_result(result)

        result.logits_output.finalize_input_logprobs.assert_called_once_with()
        metadata, tensors = _split_tensor_dict(message)
        self.assertEqual(len(tensors), 1)
        self.assertIs(tensors[0], result.logits_output.next_token_logprobs)
        received = dict(pickle.loads(pickle.dumps(metadata)))
        for name, expected_rows in rows.items():
            for original, sent, received_row, expected in zip(
                device_rows[name], message[name], received[name], expected_rows
            ):
                self.assertEqual(original.copies, 1)
                self.assertIs(sent, original.host)
                self.assertFalse(received_row.is_cuda)
                self.assertEqual(received_row.tolist(), expected)
                self.assertEqual(received_row.dtype, original.host.dtype)
            self.assertIs(getattr(result.logits_output, name), device_rows[name])

    def test_cpu_rows_and_python_ids_remain_unchanged(self):
        host_row = torch.tensor([-0.5])
        token_ids = [5, 6]
        result = make_result(
            next_token_top_logprobs_val=[host_row],
            next_token_top_logprobs_idx=[],
            next_token_token_ids_logprobs_idx=[token_ids],
        )
        message = managers_utils.get_logprob_dict_from_result(result)
        self.assertIs(message["next_token_top_logprobs_val"][0], host_row)
        self.assertEqual(message["next_token_top_logprobs_idx"], [])
        self.assertIs(message["next_token_token_ids_logprobs_idx"][0], token_ids)
        self.assertIsNone(message["next_token_token_ids_logprobs_val"])
        metadata, _ = _split_tensor_dict(message)
        received = dict(pickle.loads(pickle.dumps(metadata)))
        self.assertEqual(received["next_token_token_ids_logprobs_idx"], [[5, 6]])


if __name__ == "__main__":
    unittest.main()
