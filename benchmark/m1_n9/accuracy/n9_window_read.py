#!/usr/bin/env python3
"""Read same-boot windows from existing AK PP CSVs, engine routes and client export.

All times in the manifest are UTC epochs. log_utc_offset_seconds is the seconds
added to an unzoned engine log timestamp (AK image PST = 28800). No GPU work.
The sum of GPU forward, host gap, and data wait is the per-forward period.
y uses successful profiling requests ENDING in the window, as integ3/ybin.py;
TTFT p90 uses successful profiling requests STARTING in the window. Short
windows are iterative diagnostics, never a scored hour.
"""
import argparse
import calendar
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from n9_common import engine_records, lines, log_files


def stats(values):
    s = sorted(values)
    return {"n": len(s), "mean": statistics.mean(s), "median": statistics.median(s),
            "min": s[0], "max": s[-1], "spread": s[-1] - s[0],
            "p90": s[min(len(s) - 1, int(.9 * len(s)))]} if s else {"n": 0}


def group_for(ctl, groups):
    for group, paths in groups.items():
        if ctl in paths:
            return group
    return None


def effective_window(records, window, groups):
    starts, ends, evidence, issues = [], [], [], []
    for group in groups:
        arm = window.get("group_arms", {}).get(group, window.get("arm", window["name"]))
        for stage in range(8):
            rr = [r for r in records if group_for(r.get("ctl"), groups) == group
                  and r.get("stage") == stage and r.get("arm") == arm]
            ack = [r for r in rr if r.get("event") == "ACK"]
            end = [r for r in rr if r.get("event") == "END_ARM"]
            # Each timed arm name is unique in one boot. Multiple ACKs signal
            # a restart or a changed setting under the same label.
            if len(ack) != 1 or len(end) != 1:
                issues.append(f"{group}/PP{stage}: need one ACK and one END_ARM, got {len(ack)}/{len(end)}")
                continue
            if ack[0]["pid"] != end[0]["pid"] or ack[0]["epoch"] >= end[0]["epoch"]:
                issues.append(f"{group}/PP{stage}: mismatched worker or invalid ACK/END_ARM order")
                continue
            starts.append(ack[0]["epoch"])
            ends.append(end[0]["epoch"])
            evidence.append({"group": group, "stage": stage, "pid": ack[0]["pid"], "arm": arm,
                             "ack": ack[0]["epoch"], "end_arm": end[0]["epoch"]})
    lo = max([float(window["start"]), *starts])
    hi = min([float(window["end"]), *ends])
    if lo >= hi:
        issues.append("no common engine-effective interval")
    return lo, hi, evidence, issues


def counter_read(records, window, groups):
    stages, issues = [], []
    for group in groups:
        arm = window.get("group_arms", {}).get(group, window.get("arm", window["name"]))
        for stage in range(8):
            worker_rows = [r for r in records if group_for(r.get("ctl"), groups) == group and r.get("stage") == stage]
            rr = [r for r in worker_rows if window["start"] <= r["epoch"] <= window["end"]
                  and r.get("event") in ("ACK", "STAT", "END_ARM")
                  and (r.get("arm") == arm or (r.get("event") == "STAT" and r["epoch"] < window["end"]))]
            before = [r for r in worker_rows if r.get("arm") == arm and r["epoch"] < window["start"]
                      and r.get("event") in ("ACK", "STAT")]
            if before:
                rr.insert(0, before[-1])
            if not rr:
                issues.append(f"{group}/PP{stage}: missing engine counters in window")
                continue
            if any(r["arm"] != arm for r in rr):
                issues.append(f"{group}/PP{stage}: mixed arm labels {[r['arm'] for r in rr if r['arm'] != arm][:3]}")
            rr = [r for r in rr if r["arm"] == arm]
            if not rr:
                continue
            workers = {(r["ctl"], r["pid"]) for r in rr}
            selected = {(r["h8"], r.get("indexer", "")) for r in rr}
            if len(workers) != 1 or len(selected) != 1:
                issues.append(f"{group}/PP{stage}: worker restart or mixed selected setting")
            first, last = rr[0], rr[-1]
            delta = {k: last["counts"].get(k, 0) - first["counts"].get(k, 0)
                     for k in ("forwards", "new_tokens", "cached_tokens", "h8_calls", "trtllm_calls")}
            keys = set(last["counts"].get("indexer_calls", {})) | set(first["counts"].get("indexer_calls", {}))
            delta["indexer_calls"] = {k: last["counts"].get("indexer_calls", {}).get(k, 0) -
                                     first["counts"].get("indexer_calls", {}).get(k, 0) for k in keys}
            actual_h8 = delta["h8_calls"] > 0 and delta["trtllm_calls"] == 0
            actual_off = delta["trtllm_calls"] > 0 and delta["h8_calls"] == 0
            if not (actual_h8 if last["h8"] else actual_off):
                issues.append(f"{group}/PP{stage}: actual H8/served counts do not verify selected setting")
            if last.get("indexer") and not any(v > 0 for v in delta["indexer_calls"].values()):
                issues.append(f"{group}/PP{stage}: nonempty indexer selector lacks actual dispatch counts")
            stages.append({"group": group, "stage": stage, "pid": last["pid"], "ctl": last["ctl"],
                           "arm": arm, "effective_h8": last["h8"], "effective_indexer": last.get("indexer"),
                           "counter_start": first["epoch"], "counter_end": last["epoch"],
                           "counter_duration_seconds": last["epoch"] - first["epoch"], "delta": delta,
                           "source": last["source"]})
    return stages, issues


def csv_read(root, records, groups):
    # PP rank + PID + host filename map to group from the engine's own counters.
    mapping = defaultdict(set)
    for r in records:
        group = group_for(r.get("ctl"), groups)
        if group:
            mapping[(int(r["stage"]), int(r["pid"]))].add(group)
    out, issues, sources = defaultdict(list), [], []
    for path in sorted(Path(root).rglob("fwd-pp*-*.csv")):
        match = re.search(r"fwd-pp(\d+)-(\d+)\.csv$", path.name)
        key = tuple(map(int, match.groups()))
        gs = mapping.get(key, set())
        if len(gs) != 1:
            issues.append(f"CSV group ambiguous/missing for {path}: {sorted(gs)}")
            continue
        group = next(iter(gs))
        sources.append(str(path))
        with path.open() as stream:
            for row in csv.DictReader(stream):
                try:
                    vals = {k: float(row[k]) for k in ("wall_s", "fwd_ms", "gap_cpu_ms", "gap_dep_ms", "new_tokens", "cached_tokens")}
                except (KeyError, ValueError, TypeError):
                    issues.append(f"unparsed CSV row in {path}")
                    continue
                if vals["gap_cpu_ms"] >= 0 and vals["gap_dep_ms"] >= 0:
                    out[(group, key[0])].append(vals)
    return out, issues, sources


def decode_read(root, offset):
    out = defaultdict(list)
    stamp = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\]]*\]")
    fields = ("#queue-req", "#running-req", "#prealloc-req", "#transfer-req", "#retracted-req", "full token usage", "token usage", "pre-allocated usage")
    for path in log_files(root):
        if "decode" not in path.name:
            continue
        for line in lines(path):
            if "Decode batch" not in line:
                continue
            match = stamp.search(line)
            if not match:
                continue
            row = {"epoch": calendar.timegm(time.strptime(match[1], "%Y-%m-%d %H:%M:%S")) + offset}
            for key in fields:
                m = re.search(re.escape(key) + r": ([0-9.]+)", line)
                if m:
                    row[key] = float(m[1])
            out[str(path)].append(row)
    return out


def power_read(root, offset):
    out = defaultdict(list)
    rx = re.compile(r"N9_POWER\s+(\S+)\s+(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d(?:\.\d+)?),\s*(.*)")
    for path in log_files(root):
        if "metrics-prefill" not in path.name:
            continue
        for line in lines(path):
            m = rx.search(line)
            if not m:
                continue
            try:
                stamp = m[2].split(".")[0]
                values = [float(x.strip().split()[0]) for x in m[3].split(",")]
                if len(values) != 5:
                    continue
                gpu, clock, power, cap, util = values
                out[(m[1], int(gpu), str(path))].append({
                    "epoch": calendar.timegm(time.strptime(stamp, "%Y/%m/%d %H:%M:%S")) + offset,
                    "sm_clock_mhz": clock, "power_w": power, "power_limit_w": cap, "gpu_utilization_pct": util})
            except (ValueError, IndexError):
                continue
    return out


def temporal_blocks(csvs, clients, groups, start, end):
    """Three contiguous time blocks; not independent repetitions or boot trials."""
    blocks = []
    for b in range(3):
        lo, hi = start + (end - start) * b / 3, start + (end - start) * (b + 1) / 3
        row = {"block": b + 1, "start": lo, "end": hi, "duration_seconds": hi - lo,
               "stage1_gpu_forward_ms": {}, "prefill_new_tok_s": {}}
        for group in groups:
            rr = [r for r in csvs[(group, 0)] if lo <= r["wall_s"] < hi]
            row["stage1_gpu_forward_ms"][group] = stats([r["fwd_ms"] for r in rr])
            row["prefill_new_tok_s"][group] = sum(r["new_tokens"] for r in rr) / (hi - lo)
        completed = [r for r in clients if lo <= r["end"] < hi]
        ttft = [r["ttft_s"] for r in clients if lo <= r["start"] < hi and r["ttft_s"] is not None]
        row["y_tokens_s_gpu"] = sum(r["tokens"] for r in completed) / (hi - lo) / 32 if completed else None
        row["ttft"] = stats(ttft)
        blocks.append(row)
    summary = {"label": "three contiguous temporal blocks, 200 s each for a 600 s effective window; not independent repetitions",
               "stage1_gpu_forward_ms": {}, "prefill_new_tok_s": {}}
    for group in groups:
        summary["stage1_gpu_forward_ms"][group] = stats([b["stage1_gpu_forward_ms"][group]["mean"] for b in blocks
                                                         if b["stage1_gpu_forward_ms"][group]["n"]])
        summary["prefill_new_tok_s"][group] = stats([b["prefill_new_tok_s"][group] for b in blocks])
    summary["y_tokens_s_gpu"] = stats([b["y_tokens_s_gpu"] for b in blocks if b["y_tokens_s_gpu"] is not None])
    summary["ttft_p90_s"] = stats([b["ttft"]["p90"] for b in blocks if b["ttft"]["n"]])
    return blocks, summary


def client_read(paths):
    out, seen = [], set()
    for name in paths:
        path = Path(name)
        if not path.exists():
            continue
        for line in lines(path):
            try:
                row = json.loads(line)
                meta, met = row.get("metadata") or {}, row.get("metrics") or {}
                if meta.get("benchmark_phase") != "profiling" or row.get("error") or meta.get("was_cancelled"):
                    continue
                val = lambda k: met[k].get("value") if isinstance(met.get(k), dict) else met.get(k)
                start, end = meta["request_start_ns"] / 1e9, meta["request_end_ns"] / 1e9
                key = (meta.get("request_id"), start, end)
                if key in seen:
                    continue
                seen.add(key)
                out.append({"start": start, "end": end, "tokens": (val("input_sequence_length") or 0) + (val("output_sequence_length") or 0),
                            "ttft_s": val("time_to_first_token") / 1000 if val("time_to_first_token") is not None else None})
            except (ValueError, KeyError, TypeError):
                continue
    return out


def read(manifest):
    records = engine_records(manifest["logs"])
    csvs, csv_issues, sources = csv_read(manifest["ppdiag"], records, manifest["groups"])
    dec = decode_read(manifest["logs"], manifest["log_utc_offset_seconds"])
    power = power_read(manifest["logs"], manifest["log_utc_offset_seconds"])
    exports = manifest.get("client_exports") or [str(p) for p in Path(manifest["logs"]).rglob("profile_export.jsonl")]
    clients = client_read(exports)
    result = {"schema": "n9-windows-read/1", "scored": False, "gpu": "VR200", "cluster": "Rhea",
              "clock_power_conditions": manifest.get("clock_power_conditions", "2300 W cap expected; actual clocks/power not provided to reader"),
              "conditions": manifest.get("conditions", "9 nodes, 2xPP8 prefill groups + 4 decode nodes, 32 serving GPUs"),
              "source_csvs": sources, "client_exports": exports, "csv_issues": csv_issues, "windows": []}
    for w in manifest["windows"]:
        if float(w["end"]) <= float(w["start"]):
            raise ValueError("window end must exceed start")
        start, end, boundaries, issues = effective_window(records, w, manifest["groups"])
        if end <= start:
            result["windows"].append({**w, "valid": False, "issues": issues, "per_stage": [],
                                      "client": {"y_tokens_s_gpu": None, "ttft": {"n": 0}}})
            continue
        counters, counter_issues = counter_read(records, {**w, "start": start, "end": end}, manifest["groups"])
        issues.extend(counter_issues)
        win = {**w, "nominal_start": w["start"], "nominal_end": w["end"], "start": start, "end": end,
               "duration_seconds": end - start, "effective_boundaries": boundaries,
               "engine_routes": counters, "issues": issues,
               "per_stage": [], "stage1_forward_by_tokens": [], "prefill_new_tok_s": {}, "decode": {}, "gpu_telemetry": []}
        for group in manifest["groups"]:
            for stage in range(8):
                rr = [r for r in csvs[(group, stage)] if start <= r["wall_s"] < end]
                if not rr:
                    issues.append(f"{group}/PP{stage}: no forward CSVs")
                    continue
                gpu, host, wait = ([r[k] for r in rr] for k in ("fwd_ms", "gap_cpu_ms", "gap_dep_ms"))
                win["per_stage"].append({"group": group, "stage": stage, "n": len(rr),
                    "period_ms": stats([a + b + c for a, b, c in zip(gpu, host, wait)]),
                    "gpu_forward_ms": stats(gpu), "host_gap_ms": stats(host), "data_wait_ms": stats(wait),
                    "new_tokens_per_forward": stats([r["new_tokens"] for r in rr]),
                    "cached_tokens_per_forward": stats([r["cached_tokens"] for r in rr])})
                if stage == 0:
                    win["prefill_new_tok_s"][group] = sum(r["new_tokens"] for r in rr) / (end - start)
                    bins = defaultdict(list)
                    for r in rr:
                        bins[(int(r["new_tokens"]) // 4096, int(r["cached_tokens"]) // 65536)].append(r)
                    for (nb, cb), bucket in sorted(bins.items()):
                        win["stage1_forward_by_tokens"].append({"group": group,
                            "new_token_bin": [nb * 4096, (nb + 1) * 4096], "cached_token_bin": [cb * 65536, (cb + 1) * 65536],
                            "gpu_forward_ms": stats([r["fwd_ms"] for r in bucket]),
                            "new_tokens": stats([r["new_tokens"] for r in bucket]), "cached_tokens": stats([r["cached_tokens"] for r in bucket])})
        for source, rows in dec.items():
            rr = [r for r in rows if start <= r["epoch"] < end]
            if rr:
                keys = set().union(*(r.keys() for r in rr)) - {"epoch"}
                win["decode"][source] = {k: stats([r[k] for r in rr if k in r]) for k in sorted(keys)}
        if not win["decode"]:
            issues.append("decode queue and KV log samples missing")
        for (host, gpu, source), rows in sorted(power.items()):
            rr = [r for r in rows if start <= r["epoch"] < end]
            if rr:
                win["gpu_telemetry"].append({"host": host, "gpu": gpu, "source": source,
                    **{k: stats([r[k] for r in rr]) for k in ("sm_clock_mhz", "power_w", "power_limit_w", "gpu_utilization_pct")}})
        if len(win["gpu_telemetry"]) != 16:
            issues.append(f"prefill clocks/power telemetry covers {len(win['gpu_telemetry'])}/16 GPUs")
        completed = [r for r in clients if start <= r["end"] < end]
        ttft = [r["ttft_s"] for r in clients if start <= r["start"] < end and r["ttft_s"] is not None]
        win["client"] = {"successful_completed": len(completed), "ttft": stats(ttft),
                          "y_tokens_s_gpu": sum(r["tokens"] for r in completed) / (end - start) / 32 if completed else None,
                          "formula": "successful profiling input+output tokens by request end / window seconds / 32; TTFT by request start"}
        if not completed or not ttft:
            issues.append("client y/TTFT samples missing")
        win["temporal_blocks"], win["temporal_block_summary"] = temporal_blocks(csvs, clients, manifest["groups"], start, end)
        win["valid"] = not issues and not csv_issues
        result["windows"].append(win)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    result = read(json.loads(Path(a.manifest).read_text()))
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    for w in result["windows"]:
        print(w["name"], "VALID" if w["valid"] else "INCOMPLETE", "y", w["client"]["y_tokens_s_gpu"], "TTFT_p90_s", w["client"]["ttft"].get("p90"))
        for r in w["per_stage"]:
            print(f"  {r['group']} PP{r['stage']}: {r['period_ms']['mean']:.3f} = {r['gpu_forward_ms']['mean']:.3f} + {r['host_gap_ms']['mean']:.3f} + {r['data_wait_ms']['mean']:.3f} ms; n={r['n']}")
        for issue in w["issues"]:
            print("  MISSING:", issue)
    return 0


if __name__ == "__main__":
    sys.exit(main())
