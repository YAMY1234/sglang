"""One-process no-weights smoke through the five modified serving paths.

Bank: AttnResidual.forward, off/on, T129/16384, depths1/2/8, bank boundaries.
Norm: fused_norm_gate.rms_norm_sigmoid_gated_mxfp8, off/on, eligible/fallback.
Core: FlashInferKDAPrefillKernel.extend, nonzero state, repeated off/on/off.
Conv: causal_conv1d_fn, off/on, cached/uncached/ragged inputs and state.
SiTU: situ_and_mul_mxfp8, off/on, formal and fallback launches.
No timings or profiles are collected; each module restores its switches and
wrapper symbols. Run after candidate timing in the same task container.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os


def emit(kind, record):
    print(json.dumps(dict(record, kind=kind)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", default="bank,norm,core,conv,situ",
                        help="comma-separated smoke modules (default: all five)")
    args = parser.parse_args()
    selected = args.modules.split(",")
    available = {"bank": ("bank_candidates", "run_smoke"),
                 "norm": ("norm_smoke", "run_smoke"),
                 "core": ("core_smoke", "run_smoke"),
                 "conv": ("conv_smoke", "run_served_smoke"),
                 "situ": ("situ_smoke", "run_smoke")}
    if any(name not in available for name in selected) or len(set(selected)) != len(selected):
        parser.error("--modules must select distinct names from bank,norm,core,conv,situ")
    # AttnResidual reads this flag at import. Set it before any serving imports
    # so the bank smoke verifies enabled-at-import as well as off/on dispatch.
    os.environ["SGLANG_R1210_KDANORM_BANKQ"] = "1"
    import torch

    torch.set_num_threads(4)
    emit("environment", dict(
        gpu=torch.cuda.get_device_name(), cc=torch.cuda.get_device_capability(),
        claim=os.environ.get("GPOOL_CLAIM"), gpu_id=os.environ.get("CUDA_VISIBLE_DEVICES"),
        slurm_step=os.environ.get("SLURM_STEP_ID"),
        bank_switch="SGLANG_R1210_KDANORM_BANKQ",
        norm_switch="SGLANG_R1210_KDANORM_NORM",
        core_switch="SGLANG_R1210_KDANORM_CORE",
        conv_switch="SGLANG_R1210_KDANORM_CONV",
        situ_switch="SGLANG_R1210_KDANORM_SITU",
        bank_entrypoint="sglang.srt.layers.attn_residual.AttnResidual.forward",
        norm_entrypoint="sglang.kernels.ops.attention.fla.fused_norm_gate.rms_norm_sigmoid_gated_mxfp8",
        core_entrypoint="FlashInferKDAPrefillKernel.extend",
        conv_entrypoint="causal_conv1d_fn",
        situ_entrypoint="situ_and_mul_mxfp8", modules=selected,
    ))
    all_records, counts = [], {}
    for name in selected:
        module, function = available[name]
        smoke = getattr(importlib.import_module(module), function)
        records = smoke(torch, emit=lambda record, name=name: emit(
            record.get("kind", f"{name}_smoke"), record))
        all_records.extend(records)
        counts[f"{name}_checks"] = len(records)
    passed = all(record["passed"] for record in all_records)
    emit("done", dict(passed=passed, checks=len(all_records), **counts))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
