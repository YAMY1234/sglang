"""Tabulate and plot runs saved in results/raw/*.json.

    uv run --with matplotlib python wt/analyze.py [label ...]
"""
from __future__ import annotations

import glob
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..", "results")
COLS = [
    ("concurrency", "c", "{:>3}"),
    ("req_per_s", "req/s", "{:.3f}"),
    ("output_tok_per_s", "out tok/s", "{:.0f}"),
    ("uncached_input_tok_per_s", "new-prefill tok/s", "{:.0f}"),
    ("ttft_p50", "TTFT p50 s", "{:.2f}"),
    ("ttft_p90", "TTFT p90 s", "{:.2f}"),
    ("tpot_p50", "TPOT p50 ms", "{:.1f}"),
    ("tpot_p90", "TPOT p90 ms", "{:.1f}"),
    ("e2e_p50", "E2E p50 s", "{:.1f}"),
    ("cache_hit_rate", "hit", "{:.3f}"),
    ("spec_accept_len", "accept", "{:.2f}"),
]


def load(labels: list[str]) -> list[dict]:
    paths = [os.path.join(ROOT, "raw", f"{l}.json") for l in labels] if labels else sorted(glob.glob(os.path.join(ROOT, "raw", "*.json")))
    runs = []
    for p in paths:
        with open(p) as fh:
            r = json.load(fh)
        if r.get("levels"):
            runs.append(r)
    return runs


def table(runs: list[dict]) -> str:
    lines = ["| config | " + " | ".join(h for _, h, _ in COLS) + " |", "|" + "---|" * (len(COLS) + 1)]
    for r in runs:
        for lvl in r["levels"]:
            s = dict(lvl["summary"], concurrency=lvl["concurrency"])
            if "tpot_p50" in s and s["tpot_p50"] is not None:
                s["tpot_p50"] *= 1e3
                s["tpot_p90"] *= 1e3
            cells = [(f.format(s[k]) if s.get(k) is not None else "-") for k, _, f in COLS]
            lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot(runs: list[dict], out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for r in runs:
        cs = [l["concurrency"] for l in r["levels"]]
        S = [l["summary"] for l in r["levels"]]
        axes[0].plot([s["ttft_p50"] for s in S], [s["req_per_s"] for s in S], "o-", label=r["label"])
        axes[1].plot(cs, [s["tpot_p50"] * 1e3 for s in S], "o-", label=r["label"])
        axes[2].plot(cs, [s["ttft_p50"] for s in S], "o-", label=r["label"])
        for (x, y, c) in zip([s["ttft_p50"] for s in S], [s["req_per_s"] for s in S], cs):
            axes[0].annotate(f"c={c}", (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    axes[0].set(xlabel="TTFT p50 (s)", ylabel="requests / s", title="Throughput vs TTFT")
    axes[1].set(xlabel="concurrency", ylabel="TPOT p50 (ms)", title="Decode speed", xscale="log")
    axes[2].set(xlabel="concurrency", ylabel="TTFT p50 (s)", title="Time to first token", xscale="log")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

    for a in axes[1:]:
        a.xaxis.set_major_locator(FixedLocator([1, 4, 8, 16]))
        a.xaxis.set_minor_locator(NullLocator())
        a.xaxis.set_major_formatter(ScalarFormatter())
    for a in axes:
        a.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Qwen3.8-27B on 1x H100, PDF workload (25k in / 250 out, 80% shared prefix)")
    fig.tight_layout()
    fig.savefig(out, dpi=140)


if __name__ == "__main__":
    runs = load(sys.argv[1:])
    t = table(runs)
    print(t)
    with open(os.path.join(ROOT, "summary.md"), "w") as fh:
        fh.write(t + "\n")
    if runs:
        plot(runs, os.path.join(ROOT, "summary.png"))
