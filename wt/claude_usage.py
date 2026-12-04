"""Claude token usage of this project's Claude Code sessions (main conversation + subagents).

Reads the transcripts under ~/.claude/projects/<this project>/, counts each API response once
(responses are logged once per content block, all with the same message id and usage), and prices
them at Anthropic's first-party list prices. The user is on a subscription plan, so the dollar
figure is an API-equivalent, not a bill. Writes results/dashboard/claude_usage.csv.

    uv run --no-project python wt/claude_usage.py [--plan-weekly 83] [--plan-as-of 2026-12-04T13:30]
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "dashboard")
PROJECTS = os.path.expanduser("~/.claude/projects")

# $ per million tokens: input, output, cache read; cache writes are 1.25x (5 min TTL) / 2x (1 h TTL) input.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
}


def project_dir() -> str:
    key = re.sub(r"[^A-Za-z0-9]", "-", os.path.abspath(os.path.join(HERE, "..")))
    return os.path.join(PROJECTS, key)


def agent_names(files: list[str]) -> dict[str, str]:
    """agentId -> the description the main conversation gave the Agent call."""
    desc, names = {}, {}
    for f in files:
        if "/subagents/" in f:
            continue
        for line in open(f, errors="replace"):
            if '"Agent"' not in line and "agentId" not in line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            content = (d.get("message") or {}).get("content")
            if not isinstance(content, list):
                continue
            for c in content:
                if c.get("type") == "tool_use" and c.get("name") == "Agent":
                    desc[c["id"]] = c.get("input", {}).get("description", "")
                elif c.get("type") == "tool_result" and c.get("tool_use_id") in desc:
                    text = json.dumps(c.get("content"))
                    m = re.search(r"agentId: (a[0-9a-f]+)", text)
                    if m:
                        names[m.group(1)] = desc[c["tool_use_id"]]
    return names


def collect(pdir: str) -> list[dict]:
    files = glob.glob(os.path.join(pdir, "**", "*.jsonl"), recursive=True)
    names = agent_names(files)
    seen: dict[str, dict] = {}
    for f in files:
        m = re.search(r"agent-(a[0-9a-f]+)\.jsonl$", f)
        if m and m.group(1) not in names:  # spawned before a resume: name it by the first sentence of its brief
            try:
                brief = json.loads(open(f, errors="replace").readline())["message"]["content"]
                names[m.group(1)] = str(brief).split(".")[0][:48]
            except Exception:
                names[m.group(1)] = m.group(1)
        agent = f"子代理：{names[m.group(1)]}" if m else "主会话"
        for line in open(f, errors="replace"):
            if '"usage"' not in line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            msg = d.get("message")
            if not isinstance(msg, dict) or msg.get("role") != "assistant" or not msg.get("usage"):
                continue
            model = msg.get("model") or "?"
            if model not in PRICES:
                continue  # e.g. "<synthetic>" placeholders
            mid = msg.get("id") or d.get("requestId") or d.get("uuid")
            if mid in seen and seen[mid]["agent"] == "主会话":
                continue  # a subagent's response also echoed in a copied session keeps its subagent label
            seen[mid] = {"agent": agent, "model": model, "usage": msg["usage"], "ts": d.get("timestamp", "")}
    return list(seen.values())


def rows(calls: list[dict]) -> list[dict]:
    agg: dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
    first, last = {}, {}
    for c in calls:
        u, k = c["usage"], (c["agent"], c["model"])
        cc = u.get("cache_creation") or {}
        w1h = cc.get("ephemeral_1h_input_tokens") or 0
        w5m = cc.get("ephemeral_5m_input_tokens")
        if w5m is None:  # older records only carry the total
            w5m = (u.get("cache_creation_input_tokens") or 0) - w1h
        a = agg[k]
        a["calls"] += 1
        a["input"] += u.get("input_tokens") or 0
        a["cache_write_5m"] += w5m
        a["cache_write_1h"] += w1h
        a["cache_read"] += u.get("cache_read_input_tokens") or 0
        a["output"] += u.get("output_tokens") or 0
        first[k] = min(first.get(k, c["ts"]), c["ts"])
        last[k] = max(last.get(k, c["ts"]), c["ts"])
    out = []
    for (agent, model), a in sorted(agg.items(), key=lambda kv: (kv[0][0] != "主会话", kv[0])):
        pin, pout, pread = PRICES[model]
        cost = (a["input"] * pin + a["cache_write_5m"] * pin * 1.25 + a["cache_write_1h"] * pin * 2
                + a["cache_read"] * pread + a["output"] * pout) / 1e6
        out.append({"agent": agent, "model": model, "calls": a["calls"], "input_tokens": a["input"],
                    "cache_write_tokens": a["cache_write_5m"] + a["cache_write_1h"], "cache_read_tokens": a["cache_read"],
                    "output_tokens": a["output"], "total_tokens": a["input"] + a["cache_write_5m"] + a["cache_write_1h"] + a["cache_read"] + a["output"],
                    "api_equiv_usd": round(cost, 2), "first": first[(agent, model)][:16], "last": last[(agent, model)][:16]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-weekly", type=float, default=None, help="weekly plan usage %, from the app's usage card")
    ap.add_argument("--plan-as-of", default="")
    args = ap.parse_args()
    rs = rows(collect(project_dir()))
    for r in rs:
        r["plan_weekly_pct"] = args.plan_weekly if args.plan_weekly is not None else ""
        r["plan_as_of"] = args.plan_as_of
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "claude_usage.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rs[0].keys()))
        w.writeheader()
        w.writerows(rs)
    tot = sum(r["api_equiv_usd"] for r in rs)
    print(f"{len(rs)} rows, {sum(r['calls'] for r in rs)} calls, {sum(r['total_tokens'] for r in rs) / 1e6:.1f}M tokens, ${tot:.2f} API-equivalent")
    for r in rs:
        print(f"  {r['agent'][:40]:<40} {r['model']:<18} calls={r['calls']:>4} out={r['output_tokens']:>8,} read={r['cache_read_tokens'] / 1e6:6.1f}M ${r['api_equiv_usd']:.2f}")


if __name__ == "__main__":
    main()
