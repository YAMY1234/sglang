#!/usr/bin/env python3
"""Compare every fast SelectivePlan field to the record; time L1 triplets.

Run on the claimed GPU in the serving image. Construction timing is isolated
eager host wall time including completion of enqueued metadata copies/kernels;
it is not a scorer timing or a full-duty serving-throughput measurement.
"""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics
import sys
import time


TENSORS = (
    "items", "row_len", "row_base", "n_items", "cand_base", "sample_idx",
    "s_items", "n_s_items", "s_row_len", "s_row_base", "rank", "row_bin", "s_bin",
)
SCALARS = ("scratch", "words", "samples", "t", "topk")


def source(module):
    path = Path(module.__file__).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang-python", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timing-reps", type=int, default=3)
    parser.add_argument("--timing-iters", type=int, default=10)
    parser.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args()
    if args.timing_reps < 3 or args.timing_iters < 1:
        parser.error("require timing-reps >=3 and timing-iters >=1")
    sys.path.insert(0, str(args.sglang_python.resolve()))
    sys.path.insert(0, str(args.sglang_python.resolve().parent / "benchmark/indexer_vport"))
    import torch
    from bench_common import SHAPES, SHAPE_SOURCE

    record = importlib.import_module("sglang.kernels.ops.attention.dsa._indexer_vport.indexer")
    fast = importlib.import_module("sglang.kernels.ops.attention.dsa._indexer_vport.plan")
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(dev)
    result = {
        "status": "RUNNING", "label": "all-field exact SelectivePlan parity",
        "gpu": props.name, "sms": props.multi_processor_count,
        "host": os.uname().nodename, "claim": os.environ.get("GPOOL_CLAIM"),
        "gpus": os.environ.get("GPOOL_GPUS"), "torch": torch.__version__,
        "source": {"record": source(record), "fast": source(fast),
                   "script": {"path": str(Path(__file__).resolve()),
                              "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}},
        "shape_source": SHAPE_SOURCE,
        "sample_environment": os.environ.get("K31_PIDX_SAMPLES", "auto"),
        "cases": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    def geometry(segs):
        counts = [r for r, _ in segs]
        lasts = [r + c for r, c in segs]
        keys, base = [], 0
        for last in lasts:
            keys.append(base)
            base += (last + record.TILE - 1) // record.TILE * record.TILE
        return counts, lasts, keys

    cases = {name: (*geometry(SHAPES[name]), 2048)
             for name in ["L1"] + [f"f{i:02d}" for i in range(1, 15)]}
    l1_counts, l1_lasts, l1_keys = geometry(SHAPES["L1"])
    # Actual large-L1 geometry uses a publish plan and two one-request recovery
    # plans with the 4 GiB recovery budget; compare and time all three together.
    for i, (rows, last, key) in enumerate(zip(l1_counts, l1_lasts, l1_keys)):
        cases[f"L1_recovery_{i}"] = ([rows], [last], [key], 2048)
    cases.update({
        "L1_98304_total_keys": ([8192, 8192], [98304, 98304], [0, 98304], 2048),
        "short": ([1, 7, 8, 9, 63, 64, 65], [1, 7, 8, 9, 127, 128, 2048],
                  [0, 128, 256, 384, 512, 640, 768], 2048),
        "odd_and_zero": ([1, 7, 9, 127, 0, 257], [1, 127, 130, 12300, 65537, 200003],
                         [0, 128, 256, 512, 16384, 100096], 2048),
        "cap_crossing": ([17, 19], [record.CAP + 8, record.CAP + 32], [0, 16384], 2048),
        "sample_fp32_rounding": ([9, 17], [16777227, 16777493], [0, 16777472], 2048),
        "equal_item_stable_order": ([8] * 17, [32769] * 17,
                                    [i * 32896 for i in range(17)], 2048),
        "zero_first_requests": ([0, 0, 3], [1, record.CAP + 1, record.CAP + 3],
                                [0, 128, 16384], 2048),
        "zero_total_rows": ([0], [1], [0], 2048),
        "small_topk": ([33, 9], [20033, 70009], [0, 20224], 128),
    })
    save()
    try:
        for name, (counts, lasts, keys, topk) in cases.items():
            expected = record.SelectivePlan(counts, lasts, keys, dev, topk)
            actual = fast.SelectivePlan(counts, lasts, keys, dev, topk)
            torch.cuda.synchronize(dev)
            public = {key for key in vars(expected) if not key.startswith("_")}
            if public != set(TENSORS) | set(SCALARS):
                raise RuntimeError(f"record fields changed: {sorted(public)}")
            fields, equal = {}, True
            for key in SCALARS:
                a, e = getattr(actual, key), getattr(expected, key)
                ok = a == e
                fields[key] = {"equal": ok, "record": e, "fast": a}
                equal &= ok
            for key in TENSORS:
                a, e = getattr(actual, key), getattr(expected, key)
                ok = a.dtype == e.dtype and a.shape == e.shape and torch.equal(a, e)
                aligned = a.data_ptr() % 16 == 0 if a.numel() else True
                fields[key] = {"equal": ok, "dtype": str(a.dtype), "shape": list(a.shape),
                               "contiguous": a.is_contiguous(), "aligned16": aligned}
                if not ok and a.shape == e.shape and a.dtype == e.dtype:
                    at = (a.reshape(-1) != e.reshape(-1)).nonzero().flatten()[:8]
                    fields[key]["first_different_flat_indices"] = at.cpu().tolist()
                    fields[key]["record_values"] = e.reshape(-1)[at].cpu().tolist()
                    fields[key]["fast_values"] = a.reshape(-1)[at].cpu().tolist()
                equal &= ok and aligned and a.is_contiguous()
            result["cases"][name] = {"pass": bool(equal), "row_counts": counts,
                                     "row_lens_last": lasts, "key_bases": keys,
                                     "topk": topk, "fields": fields}
            save()
            print(json.dumps({"part": "parity", "shape": name, "pass": bool(equal)}), flush=True)
            if not equal:
                raise RuntimeError(f"all-field parity failed for {name}")

        if not args.skip_timing:
            specs = [(l1_counts, l1_lasts, l1_keys, 2048)] + [
                ([rows], [last], [key], 2048)
                for rows, last, key in zip(l1_counts, l1_lasts, l1_keys)
            ]
            records = []
            # Compilation was already completed by the exact parity cases.
            for rep in range(args.timing_reps):
                for arm, constructor in (("record_before", record.SelectivePlan),
                                         ("fast", fast.SelectivePlan),
                                         ("record_after", record.SelectivePlan)):
                    torch.cuda.synchronize(dev)
                    begin = time.perf_counter()
                    keep = [constructor(counts, lasts, keys, dev, topk)
                            for _ in range(args.timing_iters)
                            for counts, lasts, keys, topk in specs]
                    torch.cuda.synchronize(dev)
                    wall_ms = (time.perf_counter() - begin) * 1e3 / args.timing_iters
                    records.append({"rep": rep, "arm": arm, "ms_per_three_plan_group": wall_ms,
                                    "iterations": args.timing_iters, "plans_per_iteration": len(specs)})
                    del keep
            summary = {}
            for arm in ("record", "fast"):
                ms = [r["ms_per_three_plan_group"] for r in records if r["arm"].startswith(arm)]
                summary[arm] = {"median_ms": statistics.median(ms), "min_ms": min(ms),
                                "max_ms": max(ms), "spread_ms": max(ms) - min(ms),
                                "reps": len(ms)}
            result["timing"] = {
                "label": "isolated eager CPU wall plus GPU completion; warmed compilation; no graph",
                "clock_power": "not sampled; this isolates plan construction, not full-duty scorer latency",
                "group": "L1 publish + two recovery plans", "records": records, "summary": summary,
            }
            print(json.dumps({"part": "timing", "summary": summary}), flush=True)
        result["status"] = "PASS: every record plan scalar and tensor matches exactly"
        save()
    except Exception as error:
        result["status"] = "FAILED"
        result["error"] = f"{type(error).__name__}: {error}"
        save()
        raise


if __name__ == "__main__":
    main()
