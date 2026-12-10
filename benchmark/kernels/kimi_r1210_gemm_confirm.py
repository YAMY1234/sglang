#!/usr/bin/env python3
"""Snapshot the selected r1210 MXFP8 descriptors and confirm them with A/B/A.

Default: kda_fa and kda_b. The wide qkvg candidate is provisional and requires
--include-qkvg. Uses the existing rotating-operand GEMM harness without tuning:
the descriptor JSON is frozen before any worker starts and its source hash is
recorded alongside it. This is GEMM-only confirmation; run the real-layer smoke
separately for the complete served forward. Run only on the claimed GPU.

Example:
  python kimi_r1210_gemm_confirm.py confirm.jsonl --model-dir /model
  python kimi_r1210_gemm_confirm.py confirm.jsonl --model-dir /model --include-qkvg

Additional arguments are passed to kimi_r1210_gemm.py (for example
--physical-gpu 2 --rounds 5). --snapshot-only performs no GPU work.
"""

import argparse
import ast
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--include-qkvg", action="store_true")
    parser.add_argument("--runtime-source", type=Path)
    parser.add_argument("--snapshot-only", action="store_true")
    args, extra = parser.parse_known_args()
    reserved = ("--only", "--backends", "--lt-pins", "--worker", "--worker-backend")
    if any(value.split("=", 1)[0] in reserved for value in extra):
        parser.error("projection/backend/pin selection is owned by this confirmation driver")

    source = args.runtime_source
    if source is None:
        source = Path(__file__).resolve().parents[2] / "python/sglang/srt/models/kimi_k3_gemm_tactics.py"
        if not source.is_file():
            spec = importlib.util.find_spec("sglang")
            if spec is None or not spec.submodule_search_locations:
                parser.error("cannot locate runtime source; pass --runtime-source")
            source = Path(next(iter(spec.submodule_search_locations))) / "srt/models/kimi_k3_gemm_tactics.py"
    source_bytes = source.read_bytes()
    assignments = [node for node in ast.parse(source_bytes).body
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "PINS"
                           for target in node.targets)]
    if len(assignments) != 1:
        raise ValueError("Runtime source must contain exactly one literal PINS assignment")
    runtime_pins = ast.literal_eval(assignments[0].value)
    names = {"kda_fa": (".self_attn.f_a_proj", 128, 7168),
             "kda_b": (".self_attn.b_proj", 128, 7168)}
    if args.include_qkvg:
        names = {"kda_qkvg": (".self_attn.fused_qkvg_proj", 49152, 7168), **names}
    pins = {}
    for name, (suffix, n, k) in names.items():
        actual_n, actual_k, descriptor = runtime_pins[suffix]
        if (actual_n, actual_k) != (n, k) or len(descriptor) != 128:
            raise ValueError(f"Unexpected descriptor shape or length for {name}")
        int(descriptor, 16)
        pins[name] = descriptor

    args.out.parent.mkdir(parents=True, exist_ok=True)
    snapshot = Path(str(args.out) + ".pins.json")
    manifest = Path(str(args.out) + ".pins.manifest.json")
    snapshot.write_text(json.dumps(pins, indent=2) + "\n")
    command = [sys.executable, "-B", str(Path(__file__).with_name("kimi_r1210_gemm.py")),
               str(args.out), "--model-dir", args.model_dir,
               "--only", ",".join(names), "--backends", "lt_pin",
               "--lt-pins", str(snapshot), "--m", "16384", "--rounds", "5",
               "--seconds", "0.5", "--warmup-seconds", "3",
               "--max-rotations", "32", "--case-timeout", "420", *extra]
    manifest.write_text(json.dumps({
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "runtime_source": str(source.resolve()),
        "runtime_source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "snapshot": str(snapshot.resolve()),
        "snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "projections": list(names),
        "qkvg_requires_independent_confirmation": args.include_qkvg,
        "conditions": "same GPU; continuous rotating-operand A/B/A; no tuning in this run; synthetic activations and checkpoint ModelOpt weights",
        "command": command,
    }, indent=2) + "\n")
    print(json.dumps({"kind": "pin_snapshot", "snapshot": str(snapshot),
                      "manifest": str(manifest), "projections": list(names)}), flush=True)
    if args.snapshot_only:
        return 0
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
