"""Check that prefix-cache reuse does not change outputs.

Compares the prefix probe of a run against the --disable-radix-cache reference: same request,
greedy decoding, so the token ids should match and the logprobs should agree to bf16 noise.

    python wt/compare_probe.py e3p-probe-l3-mem090 [--ref e0r-no-radix-cache]
"""
from __future__ import annotations

import argparse
import json
import os

RAW = os.path.join(os.path.dirname(__file__), "..", "results", "raw")


def load(label: str) -> dict[int, dict]:
    with open(os.path.join(RAW, f"{label}.json")) as fh:
        return {p["rid"]: p for p in json.load(fh)["prefix_probe"]}


def compare(label: str, ref: str) -> list[dict]:
    a, b = load(label), load(ref)
    rows = []
    for rid, p in a.items():
        q = b[rid]
        n = min(len(p["output_ids"]), len(q["output_ids"]))
        first_div = next((i for i in range(n) if p["output_ids"][i] != q["output_ids"][i]), None)
        upto = n if first_div is None else first_div  # logprobs are only comparable on the common prefix
        dlp = [abs(p["logprobs"][i] - q["logprobs"][i]) for i in range(upto)]
        rows.append({"rid": rid, "family": p["family"], "cached_tokens": p["cached_tokens"],
                     "tokens_equal": first_div is None, "first_divergence": first_div,
                     "max_abs_dlogprob": max(dlp) if dlp else 0.0,
                     "mean_abs_dlogprob": sum(dlp) / len(dlp) if dlp else 0.0})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--ref", default="e0r-no-radix-cache")
    args = ap.parse_args()
    rows = compare(args.label, args.ref)
    print(f"{'rid':>4} {'fam':>3} {'cached':>7} {'equal':>6} {'div@':>5} {'max|dlp|':>9} {'mean|dlp|':>9}")
    for r in rows:
        print(f"{r['rid']:>4} {r['family']:>3} {r['cached_tokens']:>7} {str(r['tokens_equal']):>6} "
              f"{str(r['first_divergence']):>5} {r['max_abs_dlogprob']:>9.4f} {r['mean_abs_dlogprob']:>9.4f}")
    eq = sum(r["tokens_equal"] for r in rows)
    print(f"{eq}/{len(rows)} requests produce identical greedy tokens vs {args.ref}")
