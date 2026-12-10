#!/usr/bin/env python3
"""CPU-only control-boundary smoke; imports no SGLang package or GPU library."""

import argparse
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang-python", type=Path, required=True)
    args = parser.parse_args()
    path = args.sglang_python / "sglang/srt/model_executor/r1210_control.py"
    spec = importlib.util.spec_from_file_location("r1210_control_smoke", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(prefix="r1210-control-") as directory:
        path = Path(directory) / f"{socket.gethostname().split('.')[0]}.json"
        ctl = module.R1210Control(str(Path(directory) / "{hostname}.json"),
                                  stage=7, boot_h8=True, boot_indexer="boot")
        batch = SimpleNamespace(extend_num_tokens=16384,
                                extend_prefix_lens_cpu=[98304, 98304])

        def write(obj):
            pending = path.with_suffix(".tmp")
            pending.write_text(json.dumps(obj))
            pending.replace(path)

        write({"arm": "A", module.H8: "0", module.INDEXER: "future-a"})
        first = ctl.begin_forward(batch, 1)
        assert not module.r1210_h8_enabled(batch, True)
        assert module.r1210_indexer_mode(batch) == "future-a"
        write({"arm": "B", module.H8: "1", module.INDEXER: "future-b"})
        # A file update within a forward cannot change any of its layers.
        assert batch.k31_r1210 is first
        assert not module.r1210_h8_enabled(batch, True)
        module.record_r1210_attention(batch, False)
        module.record_r1210_indexer(batch, "served-fp8")
        before = ctl.snapshot("SMOKE")
        assert before["counts"] == {"forwards": 1, "new_tokens": 16384,
                                     "cached_tokens": 196608, "h8_calls": 0,
                                     "trtllm_calls": 1,
                                     "indexer_calls": {"served-fp8": 1}}
        ctl.begin_forward(batch, 2)
        assert module.r1210_h8_enabled(batch, False)
        assert module.r1210_indexer_mode(batch) == "future-b"
        module.record_r1210_attention(batch, True)
        after = ctl.snapshot("SMOKE")
        assert after["counts"]["forwards"] == after["counts"]["h8_calls"] == 1
        # Invalid writes keep the previously accepted setting.
        write({"arm": "bad", module.H8: 0})
        ctl.begin_forward(batch, 3)
        assert batch.k31_r1210.arm == "B" and batch.k31_r1210.h8
        # Omitted fields are the boot defaults, not the preceding arm.
        write({"arm": "defaults"})
        ctl.begin_forward(batch, 4)
        assert batch.k31_r1210.h8 and batch.k31_r1210.indexer == "boot"
        # Atomic replacement, including same-sized content, is detected.
        write({"arm": "A", module.H8: "0", module.INDEXER: "future-a"})
        ctl.begin_forward(batch, 5)
        assert batch.k31_r1210.arm == "A" and not batch.k31_r1210.h8
        print(json.dumps({"status": "PASS", "tests": ["hostname resolution",
                         "forward snapshot", "next-forward change", "engine counters",
                         "invalid write retains state", "omissions restore boot defaults",
                         "atomic replacement"], "before": before, "after": after}))


if __name__ == "__main__":
    main()
