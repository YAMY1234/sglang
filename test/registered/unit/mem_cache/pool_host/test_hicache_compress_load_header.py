import subprocess
import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="c4_load header tests require CUDA."
)

# A slot no encode wrote (all zeros) used to leave c4_load spinning forever on a chunk it never issued.
# Each case runs in its own process: a trap poisons the CUDA context.
LIMIT_S = 120
PAGE = 64
SLOT_UNITS = 4 + 64 * 26  # 16 B units: 64 B header + 26 blocks of 1 KiB


def _child(case: str) -> None:
    from sglang.kernels.ops.kvcache import hicache_compress_load as m

    dev = torch.device("cuda", 0)
    slots = torch.zeros((4, 16 * SLOT_UNITS), dtype=torch.uint8).pin_memory()
    tails = torch.zeros((1, 16), dtype=torch.uint8).pin_memory()
    if case == "encoded":
        hdr = slots[1, :64].view(torch.uint16)
        for b in range(27):
            hdr[b] = 4 + 64 * b
        slots[1, 56:60].view(torch.uint32)[0] = 0xC4 << 24
        slots[1, 64:] = torch.randint(0, 256, (slots.shape[1] - 64,), dtype=torch.uint8)
    host_idx = (torch.arange(PAGE, dtype=torch.int64) + PAGE).to(dev)  # host page 1
    dev_idx = torch.arange(PAGE, dtype=torch.int64, device=dev)
    lut = torch.zeros((32, 1 << 11), dtype=torch.int16, device=dev)
    grp = torch.zeros((26, 512), dtype=torch.uint8, device=dev)
    dk = torch.zeros((PAGE * 2, 512), dtype=torch.uint8, device=dev)
    dv = torch.zeros((PAGE * 2, 512), dtype=torch.uint8, device=dev)
    m._module().run_kv(slots, tails, host_idx, dev_idx, lut, grp, dk, dv, 0, PAGE, 64)
    torch.cuda.synchronize()
    print("DONE", flush=True)


def _run(case: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, __file__, case],
        capture_output=True,
        text=True,
        timeout=LIMIT_S,
    )


def test_c4_load_encoded_slot_completes():
    r = _run("encoded")
    assert r.returncode == 0 and "DONE" in r.stdout, r.stderr[-2000:]


def test_c4_load_unencoded_slot_traps_instead_of_hanging():
    r = _run("zero")  # TimeoutExpired here = the old hang
    assert r.returncode != 0 and "DONE" not in r.stdout, r.stdout[-2000:]


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("encoded", "zero"):
        _child(sys.argv[1])
    else:
        sys.exit(pytest.main([__file__, "-v", "-s"]))
