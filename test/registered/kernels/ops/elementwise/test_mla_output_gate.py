import unittest

import torch

from sglang.kernels.ops.elementwise.mla_output_gate import (
    covered,
    kimi_k3_mla_output_gate,
    kimi_k3_mla_output_gate_lut,
    kimi_k3_mla_output_gate_wide,
)
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


class TestMlaOutputGate(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")
        if get_device_sm() < 100:
            raise unittest.SkipTest("Kimi K3 compute kernels require SM100a+")

    def test_mla_output_gate(self):
        generator = torch.Generator(device="cuda").manual_seed(1)
        shape = (5, 12, 128)
        x = torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn(
            shape, generator=generator, device="cuda", dtype=torch.bfloat16
        )

        self.assertTrue(covered(x, gate))
        expected = x * torch.sigmoid(gate).to(torch.bfloat16)
        self.assertTrue(torch.equal(kimi_k3_mla_output_gate(x, gate), expected))

    def test_mla_output_gate_wide_bitwise(self):
        # K31PF_MLAGATE2: every bf16 gate pattern, plus shapes with a partial last block.
        generator = torch.Generator(device="cuda").manual_seed(2)
        gate_all = (
            torch.arange(-32768, 32768, device="cuda", dtype=torch.int32)
            .to(torch.int16)
            .view(torch.bfloat16)
        )
        cases = [(torch.randn(65536, generator=generator, device="cuda").to(torch.bfloat16), gate_all)]
        for shape in ((5, 12, 128), (3, 12288), (1, 16)):
            cases.append(
                tuple(
                    torch.randn(shape, generator=generator, device="cuda").to(torch.bfloat16)
                    for _ in range(2)
                )
            )
        for x, gate in cases:
            expected = kimi_k3_mla_output_gate(x, gate).view(torch.int16)
            for threads, vec, unroll in ((256, 8, 4), (256, 16, 2), (128, 8, 1)):
                with self.subTest(shape=tuple(x.shape), cfg=(threads, vec, unroll)):
                    got = kimi_k3_mla_output_gate_wide(x, gate, threads, vec, unroll)
                    self.assertTrue(torch.equal(got.view(torch.int16), expected))
            for threads, unroll in ((1024, 2), (512, 1)):
                with self.subTest(shape=tuple(x.shape), lut=(threads, unroll)):
                    got = kimi_k3_mla_output_gate_lut(x, gate, threads, unroll)
                    self.assertTrue(torch.equal(got.view(torch.int16), expected))


if __name__ == "__main__":
    unittest.main()
