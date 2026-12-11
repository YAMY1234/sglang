#!/usr/bin/env python3
"""CPU-only T2/T4 evidence reader. Missing evidence never means zero or PASS.

Inputs are existing Atrium rank stats / service JSONL, SGLang decode logs,
official AgentX aggregate JSON, and Chrome trace JSON from the opt-in probe.
No imports of SGLang, Atrium, torch, or GPU packages occur here.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


VERDICT_KEYS = ("void_count", "failed_transfer_count", "verdict_waits", "verdict_wait_us")


RANK_KEYS = ("claims", "gen_dones", "gen_lost", "landed_ok", "landed_failed",
             "plan_hit", "plan_miss", "plan_hit_pages")
KEEPER_KEYS = ("held_pages", "holds", "adopted", "declined", "dropped_pages",
               "apply_calls", "apply_us_sum", "apply_us_max", "free_calls",
               "free_us_sum", "free_us_max", "received_retracted")
STAMP = re.compile(r"\[(\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:[,.]\d+)?)([^\]]*)\]")
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
KV = re.compile(r"\b([A-Za-z_]\w*)=(" + NUM + r")(?![\d./])")


def number(value, context, *, nonnegative=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{context}: finite number required")
    if nonnegative and value < 0:
        raise ValueError(f"{context}: negative number")
    return value


def instant(value):
    if isinstance(value, (int, float)):
        return number(value, "timestamp")
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamps must carry an explicit UTC offset")
    return parsed.timestamp()


def offset(value):
    m = re.fullmatch(r"([+-])(\d\d):(\d\d)", value)
    if not m or int(m[2]) > 23 or int(m[3]) > 59:
        raise ValueError("log UTC offset must be +HH:MM or -HH:MM")
    return timezone((1 if m[1] == "+" else -1) * timedelta(hours=int(m[2]), minutes=int(m[3])))


def quantile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    # Nearest-rank empirical quantile; no interpolation across a latency tail.
    return values[max(0, math.ceil(len(values) * fraction) - 1)]


def summary(values):
    if not values:
        return {"n": 0, "median": None, "min": None, "max": None, "spread": None}
    return {"n": len(values), "median": statistics.median(values),
            "min": min(values), "max": max(values), "spread": max(values) - min(values)}


def source_lines(path):
    with Path(path).open() as stream:
        for i, line in enumerate(stream, 1):
            yield f"{Path(path).resolve()}:{i}", line


def log_stamp(line, tz):
    m = STAMP.search(line)
    if not m:
        # Rank.say's existing cfg.log_path sidecar adds an ISO wall-time prefix.
        m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\s)", line)
        if not m:
            return None, None
    timestamp = datetime.fromisoformat(m[1].replace(",", ".")).replace(tzinfo=tz).timestamp()
    return timestamp, "/".join(re.findall(r"(?:DP|TP|PP|EP)\d+", m[2])) or "unlabelled"


def fields(section):
    return {k: float(v) if any(x in v.lower() for x in ".e") else int(v)
            for k, v in KV.findall(section)}


def verdict_fields(raw, source, role):
    """Explicit zeros are evidence; absent counters from an older emitter are unknown."""
    result = {key: raw.get(key) for key in VERDICT_KEYS}
    result["stage"] = raw.get("dstore_fetch_stage")
    for key, value in result.items():
        if value is not None:
            number(value, source + " " + key)
            if int(value) != value:
                raise ValueError(f"{source}: {key} must be an integer")
    result["role"] = role
    return result


def verdict_summary(log_result):
    """Show stage-local cumulative snapshots, never add the same request across P stages."""
    stages, failed = {}, []
    for rank, rows in log_result["ranks"].items():
        # Untimed snapshots are kept by read_logs, but do not prove any window's counters.
        timed = [row for row in rows if row["time"] is not None]
        if not timed:
            continue
        row = max(timed, key=lambda value: value["time"])
        values = row.get("verdict", {**dict.fromkeys(VERDICT_KEYS), "stage": None})
        if values.get("role") != "ctx":
            continue
        stages[rank] = {**values, "time": row["time"], "source": row["source"]}
        # Preserve a failure even if a later snapshot follows a process counter reset.
        counts = [item.get("verdict", {}).get("failed_transfer_count") for item in timed]
        if any(count is not None and count > 0 for count in counts):
            failed.append(rank)
    missing = [rank for rank, row in stages.items() if any(row[key] is None for key in (*VERDICT_KEYS, "stage"))]
    status = "FAILED_TRANSFER" if failed else "UNKNOWN"
    if stages and not missing and not failed:
        status = "NO_FAILED_TRANSFER_IN_OBSERVED_SNAPSHOTS"
    return {"status": status, "failed_transfer_observed": True if failed else (False if stages and not missing else None),
            "failed_transfer_ranks": failed, "missing_counter_ranks": missing, "per_rank_stage": stages,
            "scope": "latest timestamped cumulative snapshot per rank inside [start,end); not window deltas",
            "qualification": "any failed transfer marks this arm; zero snapshots alone do not establish clean completion or T2 PASS"}


def read_logs(paths, start, end, tz):
    ranks, native, landings, warnings = defaultdict(list), defaultdict(list), [], []
    for path in paths:
        for src, line in source_lines(path):
            if "[aria-op excerpt:" in line:
                raise ValueError(f"{src}: excerpted log cannot establish complete counts")
            t, native_rank = log_stamp(line, tz)
            m = re.search(r"\[ATRIUM_SGL\]\s+(\S+)\s+stats\s*(.*)", line)
            if m:
                # Base rank stats have no timestamp. Preserve them separately; do
                # not silently apply a benchmark window to untimed evidence.
                body = m[2]
                sections = re.split(r"\s+(keeper|mover|loop|gather)\s+", body)
                parts = {"rank": sections[0]}
                parts.update(zip(sections[1::2], sections[2::2]))
                if t is not None and not start <= t < end:
                    continue
                raw = {part: fields(value) for part, value in parts.items()}
                rank_values = {k: raw["rank"].get(k, 0) for k in RANK_KEYS}
                keeper = ({k: raw["keeper"].get(k, 0) for k in KEEPER_KEYS}
                          if "keeper" in raw else None)
                # Omitted whitelisted fields mean zero in this exact emitter,
                # but a missing keeper/mover section means no evidence.
                mover = ({k: raw["mover"].get(k, 0) for k in ("loads", "load_bytes", "load_xfers")}
                         if "mover" in raw else None)
                role = re.search(r"\bdstore_role=(ctx|gen)\b", body)
                ranks[m[1]].append({"time": t, "source": src, "rank": rank_values,
                                    "keeper": keeper, "mover": mover,
                                    "verdict": verdict_fields(raw["rank"], src, role[1] if role else None)})
            m = re.search(r"\[ATRIUM_SGL\]\s+(\S+)\s+dreq landed rid=(\S+) pages=(\d+) t=(" + NUM + r")", line)
            if m and start <= float(m[4]) < end:
                landings.append({"rank": m[1], "rid": m[2], "pages": int(m[3]),
                                 "time": float(m[4]), "source": src})
            if "Decode batch," not in line or t is None or not start <= t < end:
                continue
            usage = re.search(r"pre-allocated usage:\s*(" + NUM + r")", line)
            if not usage:
                continue
            row = {"time": t, "source": src, "reserved_pages": None,
                   "preallocated_usage_rounded": float(usage[1])}
            for key in ("prealloc", "transfer", "running", "retracted", "queue"):
                found = re.search(r"#" + key + r"-req:\s*(\d+)", line)
                row[key + "_requests"] = int(found[1]) if found else None
            native[str(Path(path).resolve()) + ":" + native_rank].append(row)
    for rank, rows in ranks.items():
        if any(row["time"] is None for row in rows):
            warnings.append(f"{rank}: untimed cumulative stats retained; no profiling-window delta inferred")
    return {"ranks": dict(ranks), "native_decode_series": dict(native),
            "dreq_landed": landings, "warnings": warnings,
            "keeper_round_p99_us": None,
            "native_landing_count": None,
            "notes": ["apply sum/max cover order handling, not complete Keeper.round; they cannot yield p99",
                      "dreq landed is emitted with CLAIM send, not an independent native-landing receipt",
                      "rounded pre-allocated usage is not exact reserved pages; no percent-to-pages conversion"]}


def read_service(paths, start, end):
    records = []
    for path in paths:
        for src, line in source_lines(path):
            if not line.strip():
                continue
            row = json.loads(line)
            t = number(row.get("t"), src + " t")
            if not isinstance(row.get("counters"), dict):
                raise ValueError(f"{src}: service counters object required")
            if start <= t < end:
                records.append({"time": t, "source": src, "counters": row["counters"],
                                "messages": row.get("msgs"), "pools": row.get("pools")})
    return records


def read_trace(paths, start, end):
    """Read standard Chrome complete events/counters emitted by dstore_probe.

    Trace timestamps are Unix microseconds. Every file must have a final probe
    receipt with no dropped events. Raw samples stay distinct by host/pid/rank.
    """
    rounds, reserved, landings, receipt = defaultdict(list), defaultdict(list), defaultdict(int), []
    landing_events = []
    streams = defaultdict(list)
    identity = {}
    for path in paths:
        doc = json.loads(Path(path).read_text())
        meta = doc.get("dstore_probe") or {}
        if meta.get("complete") is not True or meta.get("dropped") != 0:
            raise ValueError(f"{path}: incomplete or overflowed diagnostic trace")
        if not meta.get("stream_id") or not isinstance(meta.get("chunk_index"), int):
            raise ValueError(f"{path}: trace stream identity/index absent")
        streams[meta["stream_id"]].append(meta)
        events = doc.get("traceEvents")
        if not isinstance(events, list):
            raise ValueError(f"{path}: traceEvents array required")
        receipt.append({"source": str(Path(path).resolve()), "metadata": meta})
        for i, event in enumerate(events):
            src = f"{Path(path).resolve()}:traceEvents[{i}]"
            t = number(event.get("ts"), src + " ts") / 1e6
            if not start <= t < end:
                continue
            args = event.get("args", {})
            rank = args.get("rank")
            if not rank:
                raise ValueError(f"{src}: explicit rank identity required")
            key = f"{meta.get('host')}:{event.get('pid')}:{rank}"
            if args.get("parallel") is not None:
                ident = identity.setdefault(key, {"parallel": args["parallel"], "keeper_rank": None})
                if ident["parallel"] != args["parallel"]:
                    raise ValueError(f"{src}: native parallel identity changed within a process")
                if args.get("keeper_rank") is not None:
                    if ident["keeper_rank"] is not None and ident["keeper_rank"] != args["keeper_rank"]:
                        raise ValueError(f"{src}: keeper rank identity changed within a process")
                    ident["keeper_rank"] = args["keeper_rank"]
            if event.get("name") == "atrium.keeper.round" and event.get("ph") == "X":
                rounds[key].append({"us": number(event.get("dur"), src + " dur"),
                                    "time": t, "source": src, "keeper": args.get("keeper")})
            elif event.get("name") == "sglang.decode.reserved" and event.get("ph") == "C":
                width = number(args.get("allocator_page_tokens"), src + " page width")
                full = number(args.get("full_private_tokens"), src + " full tokens")
                if width != 256 or full % width:
                    raise ValueError(f"{src}: expected whole pages in allocator-width 256 token units")
                reserved[key].append({"time": t, "reserved_pages": int(full // width),
                                      "source": src, **args})
            elif event.get("name") == "sglang.decode.landed" and event.get("ph") == "C":
                count = number(args.get("requests"), src + " requests")
                if int(count) != count:
                    raise ValueError(f"{src}: landing count must be integral")
                landings[key] += int(count)
                landing_events.append({"rank": key, "requests": int(count), "rids": args.get("rids"),
                                       "time": t, "source": src})
    for stream, chunks in streams.items():
        chunks.sort(key=lambda m: m["chunk_index"])
        if [m["chunk_index"] for m in chunks] != list(range(len(chunks))):
            raise ValueError(f"{stream}: missing or duplicate trace chunks")
        if not chunks[-1].get("final") or any(m.get("final") for m in chunks[:-1]):
            raise ValueError(f"{stream}: one terminal final receipt required")
    keeper = {rank: {**summary([r["us"] for r in rows]),
                     "p99_us": quantile([r["us"] for r in rows], .99), "samples": rows}
              for rank, rows in rounds.items()}
    return {"keeper": keeper, "reserved_pages_over_time": dict(reserved),
            "native_landing_counts": dict(landings), "receipts": receipt,
            "native_landing_events": landing_events,
            "rank_identity": identity,
            "all_expected_members_and_window_covered": None,
            "label": "instrumented diagnostic only; excluded from no-read TPOT timing arms"}


def compare_members(groups, log_result):
    result = {}
    ranks = log_result["ranks"]
    for group, members in groups.items():
        if len(members) != 4 or len(set(members)) != 4:
            raise ValueError(f"{group}: DCP group requires four distinct explicit members")
        latest = {m: ranks[m][-1] if ranks.get(m) else None for m in members}
        values = [r["keeper"]["held_pages"] for r in latest.values() if r and r["keeper"] is not None]
        stamps = [r["time"] for r in latest.values() if r and r["time"] is not None]
        # Equality across asynchronous snapshots is descriptive, not a barrier-
        # aligned all-member retention invariant or a native landing proof.
        result[group] = {"members": latest, "observed_members": len(values),
                         "held_page_counts_equal_at_latest_samples": len(set(values)) == 1 if len(values) == 4 else None,
                         "sample_skew_s": max(stamps) - min(stamps) if len(stamps) == 4 else None,
                         "claim_adopt_native_landing_consistent": None,
                         "reason": "cumulative CLAIM, completed adopt and current held pages have distinct lifetimes; match per-request/member receipts before a T2 pass"}
    return result


def read_tpot(path, statistic):
    doc = json.loads(Path(path).read_text())
    try:
        value = doc["request_metrics"]["latency"]["tpot"][statistic]
    except KeyError as exc:
        raise ValueError(f"{path}: official tpot.{statistic} absent") from exc
    return number(value, str(path) + " TPOT") * 1000  # official AgentX seconds


def official_window(export_path, benchmark_path):
    export = json.loads(Path(export_path).read_text())
    endpoints = [datetime.fromisoformat(export[k].replace("Z", "+00:00")) for k in ("start_time", "end_time")]
    receipts = {}
    for src, line in source_lines(benchmark_path):
        if "PhaseRecordsStats(phase=CreditPhase.PROFILING," not in line:
            continue
        start = re.search(r"\bstart_ns=(\d+)", line)
        end = re.search(r"\brequests_end_ns=(\d+)", line)
        if start and end:
            receipts[(int(start[1]) / 1e9, int(end[1]) / 1e9)] = src
    if len(receipts) != 1:
        raise ValueError(f"{benchmark_path}: exactly one absolute profiling window required")
    (start, end), source = next(iter(receipts.items()))
    if end <= start:
        raise ValueError(f"{benchmark_path}: invalid profiling interval")
    if all(t.tzinfo is not None for t in endpoints):
        matches = [abs(t.timestamp() - x) <= .001 for t, x in zip(endpoints, (start, end))]
        if not all(matches):
            raise ValueError(f"{export_path}: export differs from absolute profiling receipt")
        tz = endpoints[0].tzinfo
    elif all(t.tzinfo is None for t in endpoints):
        walls = [t.replace(tzinfo=timezone.utc).timestamp() for t in endpoints]
        shift = round((walls[0] - start) / 60) * 60
        if abs(shift) >= 86400 or any(abs(w - t - shift) > .001 for w, t in zip(walls, (start, end))):
            raise ValueError(f"{export_path}: naive export clock cannot be bound to profiling receipt")
        tz = timezone(timedelta(seconds=shift))
    else:
        raise ValueError(f"{export_path}: mixed timezone endpoints")
    return start, end, tz, source


def no_read_proof(paths, expected_readers, start, end, tz):
    if len(expected_readers) != 8 or len(set(expected_readers)) != 8:
        return {"proven": None, "reason": "eight distinct explicit P PP8 readers required"}
    evidence = read_logs(paths, 0, float("inf"), tz)
    proofs = {}
    for rank in expected_readers:
        rows = [r for r in evidence["ranks"].get(rank, []) if r["time"] is not None]
        before = [r for r in rows if r["time"] <= start]
        after = [r for r in rows if r["time"] >= end]
        if not before or not after:
            return {"proven": None, "reason": f"{rank}: timestamped snapshots do not bracket profiling window"}
        lo, hi = max(before, key=lambda r: r["time"]), min(after, key=lambda r: r["time"])
        selected = [r for r in rows if lo["time"] <= r["time"] <= hi["time"]]
        if any(r["mover"] is None for r in selected):
            return {"proven": None, "reason": f"{rank}: mover stats unavailable"}
        if any(any(r["mover"][key] != 0 for key in ("loads", "load_bytes", "load_xfers"))
               or r["rank"]["plan_hit"] != 0 or r["rank"]["plan_hit_pages"] != 0 for r in selected):
            return {"proven": False, "reason": f"{rank}: read/plan-hit counters are nonzero"}
        proofs[rank] = {"before": lo["source"], "after": hi["source"]}
    return {"proven": True, "readers": proofs,
            "definition": "all P mover loads/bytes/xfers and plan-hit counters zero in cumulative snapshots bracketing profile"}


def compare_tpot(manifest_path):
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text())
    statistic = manifest.get("statistic", "p50")
    if statistic not in ("p50", "p90", "mean"):
        raise ValueError("TPOT statistic must be p50, p90 or mean")
    runs = manifest.get("runs", [])
    if len(runs) < 9 or len(runs) % 3:
        raise ValueError("at least three complete A/B/A triplets required (nine runs)")
    expected = ["native", "dstore_no_read", "native"] * (len(runs) // 3)
    if [r.get("arm") for r in runs] != expected:
        raise ValueError("run order must be native / dstore_no_read / native, repeated")
    fixed = ("nodes", "gpu_ids", "shape", "replay_sha256", "clock_policy", "power_limit_w", "source_sha")
    anchor = runs[0]
    values, receipts, problems = [], [], []
    previous_end = None
    seen_paths, seen_inodes, seen_content = set(), set(), set()
    no_reads = []

    def artifact(value):
        artifact_path = Path(value)
        artifact_path = artifact_path if artifact_path.is_absolute() else path.parent / artifact_path
        artifact_path = artifact_path.resolve(strict=True)
        if not artifact_path.is_file():
            raise ValueError(f"{artifact_path}: artifact is not a file")
        return artifact_path

    for i, run in enumerate(runs):
        for key in fixed:
            if not run.get(key) or run[key] != anchor.get(key):
                raise ValueError(f"run {i}: missing or changed {key}; same-node A/A comparison refused")
        start, end = instant(run.get("start")), instant(run.get("end"))
        if end <= start or previous_end is not None and start < previous_end:
            raise ValueError(f"run {i}: invalid or overlapping chronological window")
        previous_end = end
        aggregate = artifact(run["aggregate"])
        inode = (aggregate.stat().st_dev, aggregate.stat().st_ino)
        digest = hashlib.sha256(aggregate.read_bytes()).hexdigest()
        if aggregate in seen_paths or inode in seen_inodes or digest in seen_content:
            raise ValueError(f"run {i}: duplicate aggregate path, inode or content; independent runs required")
        seen_paths.add(aggregate)
        seen_inodes.add(inode)
        seen_content.add(digest)
        export_path, benchmark_path = artifact(run["profile_export"]), artifact(run["benchmark_log"])
        official_start, official_end, tz, window_source = official_window(export_path, benchmark_path)
        if abs(start - official_start) > .001 or abs(end - official_end) > .001:
            raise ValueError(f"run {i}: manifest window does not match official profiling receipts")
        if run.get("profiled") is not False:
            problems.append(f"run {i}: explicitly unprofiled timing required")
        if run.get("clean_completion") is not True:
            problems.append(f"run {i}: missing clean completion receipt")
        condition_path = artifact(run["conditions_source"])
        # A plan, job.json and telemetry use different schemas. Mere existence
        # cannot prove actual same-node/replay/clock equality; keep this gate open.
        if run["arm"] == "dstore_no_read":
            logs = [artifact(p) for p in run.get("no_read_logs", [])]
            rank_tz = offset(run["rank_log_utc_offset"])
            rank_tz_source = artifact(run["rank_log_timezone_source"])
            proof = no_read_proof(logs, run.get("expected_readers", []), start, end, rank_tz)
            no_reads.append({"run": i, "rank_log_utc_offset": run["rank_log_utc_offset"],
                             "timezone_source": str(rank_tz_source), **proof})
            if proof["proven"] is not True:
                problems.append(f"run {i}: no-read evidence absent or failed")
        value = read_tpot(aggregate, statistic)
        values.append(value)
        receipts.append({"run": i, "arm": run["arm"], "tpot_ms": value,
                         "source": str(aggregate) + f":request_metrics.latency.tpot.{statistic}",
                         "aggregate_sha256": digest, "window_source": window_source,
                         "conditions_source": str(condition_path)})
    pairs, deviations = [], []
    for i in range(0, len(values), 3):
        a1, b, a2 = values[i:i + 3]
        pairs.append(abs(a2 - a1))
        deviations.append(b - (a1 + a2) / 2)
    a = [v for i, v in enumerate(values) if i % 3 != 1]
    b = values[1::3]
    # Conservative empirical noise band, not a confidence interval. It includes
    # both within-triplet A/A drift and the full observed native repeat range.
    noise = max(max(pairs), max(a) - min(a))
    delta = statistics.median(deviations)
    classification = "tied" if abs(delta) <= noise else "slower" if delta > 0 else "faster"
    return {"label": "no-read TPOT mechanism comparison, not scored y", "statistic": statistic,
            "native_ms": summary(a), "dstore_no_read_ms": summary(b),
            "aa_abs_differences_ms": pairs, "paired_deltas_ms": deviations,
            "median_paired_delta_ms": delta, "aa_noise_floor_ms": noise,
            "descriptive_classification": classification, "verdict": None,
            "runtime_conditions_verified": False,
            "conditions_gap": "source-specific runtime node/GPU/clock/power/replay/boot and clean-completion receipts need adjudication; manifest booleans are not proof",
            "problems": problems, "receipts": receipts, "no_read_proofs": no_reads,
            "conditions": {k: anchor[k] for k in fixed},
            "noise_definition": "max(within-triplet absolute A2-A1, full native run range); tied inside this spread"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    logs = commands.add_parser("logs")
    logs.add_argument("--rank-log", action="append", default=[])
    logs.add_argument("--service-stats", action="append", default=[])
    logs.add_argument("--trace", action="append", default=[])
    logs.add_argument("--members", help="JSON object: DCP group -> four exact rank names")
    logs.add_argument("--start", required=True)
    logs.add_argument("--end", required=True)
    logs.add_argument("--log-utc-offset", required=True)
    compare = commands.add_parser("compare-tpot")
    compare.add_argument("manifest")
    for command in (logs, compare):
        command.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        if args.command == "compare-tpot":
            result = compare_tpot(args.manifest)
        else:
            start, end = instant(args.start), instant(args.end)
            if end <= start:
                raise ValueError("window end must be after start")
            result = read_logs(args.rank_log, start, end, offset(args.log_utc_offset))
            result["window"] = {"start": args.start, "end": args.end, "rule": "[start,end)"}
            result["service"] = read_service(args.service_stats, start, end)
            result["diagnostic"] = read_trace(args.trace, start, end)
            result["members"] = compare_members(json.loads(Path(args.members).read_text()), result) if args.members else {}
            result["verdict_counters"] = verdict_summary(result)
            result["T2_pass"] = None
            result["T4_some_exact_page_samples_available"] = bool(result["diagnostic"]["reserved_pages_over_time"])
            result["T4_full_test_pass"] = None
            result["scheduler_no_new_gpu_sync"] = None
        Path(args.out).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if args.command == "logs":
            print(json.dumps({"verdict_counters": result["verdict_counters"]}, indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
