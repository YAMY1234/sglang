"""Variant R, step 1 (local, CPU, no tokenizer): select and plan the replay from the trace file.

    # traces.jsonl from https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k
    uv run --no-project python make_trace_plan.py /path/to/traces.jsonl [--seed 0]

Writes ../results/workloads/wR_cc256k_s{seed}.plan.json (selection summary, per-level lane windows,
and only the trace requests those windows and their warm-ups touch) and prints the per-level stats.
Step 2 (Modal CPU) materializes the prompts: modal run build_workloads.py --variants R --trace-plan <plan>.
"""
from __future__ import annotations

import argparse
import json
import os

import workload

ap = argparse.ArgumentParser()
ap.add_argument("traces")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lmin", type=int, default=0)
ap.add_argument("--out", default="")
a = ap.parse_args()
tp = workload.r_trace_plan(a.traces, a.seed, a.lmin)
out = a.out or os.path.join(os.path.dirname(__file__), "..", "results", "workloads", f"wR_cc256k_s{a.seed}.plan.json")
with open(out, "w") as fh:
    json.dump(tp, fh, separators=(",", ":"))
fake = {"spec": {"seed": tp["seed"]}, "reqs": tp["reqs"], "plan": tp["plan"], "trace_ids": tp["trace_ids"], "pool": [0]}
print(json.dumps({"plan": out, "band_keep_prob": tp["band_keep_prob"], "traces": tp["traces"],
                  "kept_traces": tp["kept_traces"], "kept": tp["kept_stats"],
                  "levels": workload.r_level_stats(fake)}, indent=1))
