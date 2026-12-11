#!/usr/bin/env python3
"""Descriptive V1/V2 c37 comparison; never changes the registered gate."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).parent
spec = importlib.util.spec_from_file_location("v2acc_reader", ROOT / "compare.py")
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


def read_case(run, mode, pass_name, result):
    records, sources = {}, {}
    for arm in ("off1", mode, "off2"):
        path = run / arm / "eval_pre/tok" / (pass_name + ".jsonl")
        raw = path.read_bytes()
        found = [(line, json.loads(value)) for line, value in enumerate(raw.splitlines(), 1)
                 if value and json.loads(value).get("id") == "c37.t2"]
        if len(found) != 1:
            raise ValueError(f"{path}: expected exactly one c37.t2, found {len(found)}")
        line, record = found[0]
        errors = reader.response_errors(record, f"{mode}/{pass_name}/{arm}/c37.t2")
        if errors:
            raise ValueError(errors)
        records[arm] = record
        sources[arm] = {"path": str(path), "line": line,
                        "sha256": hashlib.sha256(raw).hexdigest()}
    pairs = {}
    for x, y in ((mode, "off1"), (mode, "off2"), ("off1", "off2")):
        pair = reader.upstream.pair([records[x]], [records[y]])["rows"][0]
        pairs[x + "_vs_" + y] = {key: pair[key] for key in
                                  ("d1", "d2", "mad", "first_same", "same_prefix", "identical")}
        pairs[x + "_vs_" + y]["first_different_token_1based"] = (
            None if pair["identical"] else pair["same_prefix"] + 1)
    group = "first" if pass_name == "T2" else "rehit_c1"
    gate = result["groups"][group]["d1"]
    bracket = min(pairs[mode + "_vs_" + arm]["d1"] for arm in ("off1", "off2"))
    return {"pass": pass_name, "id": "c37.t2", "group": group, "sources": sources,
            "arms": {arm: {**{key: record.get(key) for key in
                      ("prompt_tokens", "cached_tokens", "completion_tokens", "answer", "answer_ok", "text")},
                      "tokens_1_2": record["tokens"][:2],
                      "chosen_logprobs_1_2": record["logprobs"][:2],
                      "top1_1_2": record["top"][:2]} for arm, record in records.items()},
            "pairs": pairs, "d1_bracket": bracket, "d1_group_floor_max": gate["floor"]["max"],
            "d1_p99_bar": gate["p99_bar"], "d1_above_p99_bar": bracket > gate["p99_bar"],
            "d1_above_group_floor_max": bracket > gate["floor"]["max"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-run", type=Path, required=True)
    parser.add_argument("--v2-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = {"scope": "Descriptive T2/c37.t2 and its TT.r1 re-hit comparison. Each experiment uses its own registered OFF/OFF floor; historical V1 values never enter the V2 gate.",
              "experiments": {}}
    for mode, run in (("v1", args.v1_run), ("v2", args.v2_run)):
        path = run / "read/result.json"
        raw = path.read_bytes()
        result = json.loads(raw)
        if result["invalid"]:
            raise ValueError(f"{path}: gate is invalid: {result['invalid']}")
        output["experiments"][mode] = {
            "read": {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                     "verdict": result["verdict"]},
            "cases": [read_case(run, mode, pass_name, result) for pass_name in ("T2", "TT.r1")]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
