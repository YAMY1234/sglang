"""Variant R, step 1 (local, CPU, no tokenizer): select and plan the replay from the trace file.

    # traces.jsonl from https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k
    uv run --no-project python make_trace_plan.py /path/to/traces.jsonl [--seed 0]

Writes ../results/workloads/wR_cc256k_s{seed}.plan.json (selection summary, per-level lane windows,
and only the trace requests those windows and their warm-ups touch) and prints the per-level stats.
With --trees it also writes wR_cc256k_s{seed}.trees.json.gz, the end-to-end replay's session trees
(replay.r_tree_file); upload it next to the workload:
    modal volume put wt-yangmin-results ../results/workloads/wR_cc256k_s0.trees.json.gz /workloads/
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
ap.add_argument("--trees", action="store_true")
a = ap.parse_args()
tp = workload.r_trace_plan(a.traces, a.seed, a.lmin)
out = a.out or os.path.join(os.path.dirname(__file__), "..", "results", "workloads", f"wR_cc256k_s{a.seed}.plan.json")
with open(out, "w") as fh:
    json.dump(tp, fh, separators=(",", ":"))
fake = {"spec": {"seed": tp["seed"]}, "reqs": tp["reqs"], "plan": tp["plan"], "trace_ids": tp["trace_ids"], "pool": [0]}
print(json.dumps({"plan": out, "band_keep_prob": tp["band_keep_prob"], "traces": tp["traces"],
                  "kept_traces": tp["kept_traces"], "kept": tp["kept_stats"],
                  "levels": workload.r_level_stats(fake)}, indent=1))
if a.trees:
    import gzip

    import replay

    tf = replay.r_tree_file(a.traces, a.seed, a.lmin)
    tout = os.path.join(os.path.dirname(out), f"wR_cc256k_s{a.seed}.trees.json.gz")
    with gzip.open(tout, "wt") as fh:
        json.dump(tf, fh, separators=(",", ":"))
    print(json.dumps({"trees": tout, "n": len(tf["trees"]), "warm": len(tf["warm"]), "measure": len(tf["measure"]),
                      "chain_kinds": tf["chain_kinds"]}))
