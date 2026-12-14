#!/usr/bin/env python3
"""Read-only, stdlib decode log reducer; run where the logs already live.

No subprocesses or GPU imports. Output is a small JSON summary with source paths.
Throughput is trailing-interval weighted; instantaneous state is forward-held.
The latter is explicitly an estimate from sampled state, never exact occupancy.
"""
import argparse
import bisect
import collections
import datetime as dt
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

STAMP = re.compile(r"\[?(\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:[.,]\d+)?)(Z|[+-]\d\d:\d\d)?")
RANK = re.compile(r"\b(DP|TP|EP|PP)(\d+)\b")
ATTR = re.compile(r"\[ATRIUM_SGL\]\s+(\S+)\s+stats\s+(.*)")
FIELDS = {
    "R": "#running-req", "Q": "#queue-req", "P": "#prealloc-req",
    "T": "#transfer-req", "X": "#retracted-req", "F": "#full token",
    "U": "full token usage", "MN": "mamba num", "MU": "mamba usage",
    "PA": "pre-allocated usage", "AL": "accept len",
    "tps": "gen throughput (token/s)",
}
WINDOWS = [(x, x + 600) for x in range(0, 3600, 600)] + [(0, 3600), (600, 3600)]


def timestamp(line, offset):
    m = STAMP.search(line)
    if not m:
        return None
    text = m[1].replace(",", ".") + (m[2] or "")
    value = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone(dt.timedelta(hours=offset)))
    return value.timestamp()


def native_rank(line):
    return {k: int(v) for k, v in RANK.findall(line)}


def qtile(values, q):
    values = sorted(values)
    return values[max(0, math.ceil(q * len(values)) - 1)] if values else None


def weighted_quantile(pairs, q):
    pairs = sorted((x, w) for x, w in pairs if w > 0)
    total = sum(w for _, w in pairs)
    if total <= 0:
        return None
    current = 0
    for x, weight in pairs:
        current += weight
        if current >= total * q:
            return x
    return pairs[-1][0]


def overlap(a, b, lo, hi):
    return max(0.0, min(b, hi) - max(a, lo))


def load(paths, t0, offset=-8, atrium_offset=None, sparse_gen_lost_zero=False):
    streams = collections.defaultdict(list)
    counters = collections.defaultdict(list)
    retract = collections.defaultdict(list)
    sources = []
    for path in paths:
        path = str(path)
        digest = hashlib.sha256()
        nlines = ndecode = ncounters = nwarnings = 0
        untimed_stats = 0
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rb") as handle:
            for nlines, raw in enumerate(handle, 1):
                digest.update(raw)
                if not any(key in raw for key in (b"Decode batch", b"Retract requests", b"Testing retraction", b"[ATRIUM_SGL]")):
                    continue
                line = raw.decode("utf-8", errors="replace")
                t = timestamp(line, offset)
                rank = native_rank(line)
                key = (rank.get("DP", -1), rank.get("TP", -1), rank.get("EP", -1), path)
                if "Decode batch" in line and t is not None:
                    body = line.split("Decode batch", 1)[1]
                    pairs = dict(part.rsplit(": ", 1) for part in body.split(", ") if ": " in part)
                    row = {"t": t - t0, "line": nlines}
                    for short, long in FIELDS.items():
                        if long in pairs:
                            try:
                                row[short] = float(pairs[long].strip())
                            except ValueError:
                                pass
                    row["graph"] = pairs.get("cuda graph", "").strip() == "True"
                    if "R" in row and "tps" in row:
                        streams[key].append(row)
                        ndecode += 1
                if "Retract requests" in line or "Testing retraction" in line:
                    n = re.search(r"#retracted_reqs:\s*(\d+)", line)
                    retract[key].append({"t": None if t is None else t - t0,
                                         "requests": int(n[1]) if n else None,
                                         "testing": "Testing retraction" in line,
                                         "source": path + ":" + str(nlines),
                                         "text": line.strip()})
                    nwarnings += 1
                match = ATTR.search(line)
                if match:
                    at = timestamp(line, offset if atrium_offset is None else atrium_offset)
                    if at is None:
                        untimed_stats += 1
                    body = re.split(r"\s+(?:keeper|mover|loop|gather)\s+", match[2], 1)[0]
                    cm = re.search(r"\bgen_lost=(\d+)\b", body)
                    count = int(cm[1]) if cm else (0 if sparse_gen_lost_zero else None)
                    counters[(match[1], path)].append({"t": None if at is None else at - t0,
                                                       "gen_lost": count, "line": nlines})
                    ncounters += 1
        sources.append({"path": path, "sha256_uncompressed": digest.hexdigest(),
                        "lines": nlines, "decode_lines": ndecode,
                        "atrium_stats_lines": ncounters, "untimed_atrium_stats": untimed_stats,
                        "retraction_warning_lines": nwarnings})
    for rows in streams.values():
        rows.sort(key=lambda r: r["t"])
    for rows in counters.values():
        rows.sort(key=lambda r: -math.inf if r["t"] is None else r["t"])
    return streams, counters, retract, sources


def state_summary(rows, lo, hi):
    # Do not extrapolate across holes or beyond the final sample.
    weighted = collections.defaultdict(list)
    coverage = 0.0
    max_gap = 0.0
    for previous, current in zip(rows, rows[1:]):
        gap = current["t"] - previous["t"]
        if overlap(previous["t"], current["t"], lo, hi):
            max_gap = max(max_gap, gap)
        width = overlap(previous["t"], current["t"], lo, hi)
        if width <= 0 or gap > 10:
            continue
        coverage += width
        for field in FIELDS:
            if field == "tps" or field not in previous:
                continue
            weighted[field].append((previous[field], width))
        if previous.get("MU", 0) >= .5 and "MN" in previous:
            weighted["slot_capacity_est"].append((previous["MN"] / previous["MU"], width))
        if previous.get("U", 0) >= .5 and "F" in previous:
            weighted["kv_capacity_tokens_est"].append((previous["F"] / previous["U"], width))
        if all(f in previous for f in ("R", "AL", "tps")) and previous["tps"] > 0:
            weighted["step_ms_est"].append((1000 * previous["R"] * previous["AL"] / previous["tps"], width))
        if all(f in previous for f in ("R", "T", "MN")):
            weighted["mamba_minus_R_T"].append((previous["MN"] - previous["R"] - previous["T"], width))
    out = {}
    for field, pairs in weighted.items():
        total = sum(w for _, w in pairs)
        out[field] = {"mean": sum(x * w for x, w in pairs) / total,
                      "p50": weighted_quantile(pairs, .5), "p90": weighted_quantile(pairs, .9),
                      "max": max(x for x, _ in pairs)}
        if field in ("Q", "P", "T", "X"):
            out[field]["fraction_positive"] = sum(w for x, w in pairs if x > 0) / total
        if field in ("MU", "U"):
            out[field]["fraction_ge_0995"] = sum(w for x, w in pairs if x >= .995) / total
    return out, coverage, max_gap


def window_summary(rows, events, lo, hi):
    state, coverage, max_gap = state_summary(rows, lo, hi)
    generated = tps_coverage = al_denom = al_tokens = 0.0
    for previous, current in zip(rows, rows[1:]):
        width = overlap(previous["t"], current["t"], lo, hi)
        if width <= 0 or current["t"] - previous["t"] > 10:
            continue
        generated += current["tps"] * width
        tps_coverage += width
        if current.get("AL", 0) > 0:
            al_tokens += current["tps"] * width
            al_denom += current["tps"] * width / current["AL"]
    inside = [r for r in rows if lo <= r["t"] < hi]
    warning = [r for r in events if r["t"] is not None and lo <= r["t"] < hi]
    native = [r for r in warning if not r["testing"]]
    return {"window": [lo, hi], "samples": len(inside),
            "source_line_first": inside[0]["line"] if inside else None,
            "source_line_last": inside[-1]["line"] if inside else None,
            "state_time_weighted_est": state,
            "state_coverage_s": coverage, "max_log_gap_s": max_gap,
            "gen_throughput_tps_interval_est": generated / (hi - lo),
            "gen_throughput_tps_over_coverage_est": generated / tps_coverage if tps_coverage else None,
            "gen_throughput_coverage_s": tps_coverage,
            "accept_length_token_weighted_est": al_tokens / al_denom if al_denom else None,
            "sglang_retract_events_measured": len(native),
            "sglang_retract_requests_measured": sum(r["requests"] for r in native) if all(r["requests"] is not None for r in native) else None,
            "testing_retraction_events": sum(r["testing"] for r in warning),
            "cuda_graph_false_samples": sum(not r["graph"] for r in inside)}


def counter_windows(rows):
    timed = [r for r in rows if r["t"] is not None and r["gen_lost"] is not None]
    times = [r["t"] for r in timed]
    out = []
    for lo, hi in WINDOWS:
        left = bisect.bisect_right(times, lo) - 1
        right = bisect.bisect_left(times, hi) - 1
        inside = [r for r in timed if lo <= r["t"] < hi]
        answer = {"window": [lo, hi], "gen_lost_delta_est": None,
                  "reason": "No timed explicit counter bracketing start/end"}
        if left >= 0 and right >= left:
            a, b = timed[left], timed[right]
            delta = b["gen_lost"] - a["gen_lost"]
            if delta >= 0:
                answer.update(gen_lost_delta_est=delta,
                              baseline_t=a["t"], final_t=b["t"],
                              source_line_first=a["line"], source_line_last=b["line"],
                              reason="Difference of latest cumulative samples at/before boundaries; boundary quantization applies")
            else:
                answer["reason"] = "Counter reset in window; delta unknown"
        elif inside:
            answer["observed_first"] = inside[0]["gen_lost"]
            answer["observed_last"] = inside[-1]["gen_lost"]
        out.append(answer)
    return out


def extract(paths, t0_iso, offset=-8, atrium_offset=None, sparse_gen_lost_zero=False):
    t0 = dt.datetime.fromisoformat(t0_iso.replace("Z", "+00:00")).timestamp()
    streams, counters, retract, sources = load(paths, t0, offset, atrium_offset, sparse_gen_lost_zero)
    by_dp = collections.defaultdict(list)
    for key, rows in streams.items():
        if any(0 <= r["t"] < 3600 for r in rows):
            by_dp[key[0]].append(key)
    chosen = {dp: min(keys, key=lambda k: (k[1], k[2], k[3])) for dp, keys in by_dp.items()}
    result = {"t0_utc": t0_iso, "log_utc_offset_hours": offset,
              "sources": sources, "dps": {}, "atrium_gen_lost": [],
              "method": {"classification": "Measured rounded log samples; time interpolation, interval integration, inferred capacities/step and boundary deltas are estimated",
                         "state": "Forward hold from each sample to next, no extrapolation; gaps >10s excluded",
                         "throughput": "Current logged throughput applies backwards to preceding log timestamp",
                         "acceptance": "sum(tps*dt)/sum(tps*dt/AL), approximating proposal-request-step weighting",
                         "representative": "Smallest TP then EP per DP; duplicated tensor/expert ranks are not summed",
                         "gen_lost": "Per Atrium rank, not summed across replicated TP ranks; absent means unknown unless sparse emitter explicitly authorized",
                         "timezone": "Caller must verify offset against profiling T0 and log evidence"}}
    for dp, key in sorted(chosen.items()):
        result["dps"][str(dp)] = {"rank": dict(zip(("DP", "TP", "EP"), key[:3])),
                                  "source": key[3],
                                  "other_streams": [list(k) for k in by_dp[dp] if k != key],
                                  "windows": [window_summary(streams[key], retract[key], lo, hi) for lo, hi in WINDOWS]}
    for (rank, path), rows in sorted(counters.items()):
        counts = [r["gen_lost"] for r in rows if r["gen_lost"] is not None]
        result["atrium_gen_lost"].append({"rank": rank, "source": path,
                                         "timed_samples": sum(r["t"] is not None for r in rows),
                                         "untimed_samples": sum(r["t"] is None for r in rows),
                                         "explicit_or_authorized_counter_samples": sum(r["gen_lost"] is not None for r in rows),
                                         "all_file_counter_min": min(counts) if counts else None,
                                         "all_file_counter_max": max(counts) if counts else None,
                                         "windows": counter_windows(rows)})
    result["retraction_warning_examples"] = [e for events in retract.values() for e in events if e["t"] is not None and 0 <= e["t"] < 3600][:20]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t0", required=True)
    ap.add_argument("--log-utc-offset-hours", type=float, default=-8)
    ap.add_argument("--atrium-utc-offset-hours", type=float)
    ap.add_argument("--sparse-gen-lost-zero", action="store_true", help="Only after verifying this run's sparse whitelist emitter includes gen_lost")
    ap.add_argument("paths", nargs="+", help="Log files or directory (all *_decode_w*.out)")
    args = ap.parse_args()
    paths = []
    for value in args.paths:
        path = Path(value)
        paths.extend(sorted(path.glob("*_decode_w*.out")) if path.is_dir() else [path])
    answer = extract(paths, args.t0, args.log_utc_offset_hours,
                     args.atrium_utc_offset_hours, args.sparse_gen_lost_zero)
    print(json.dumps(answer, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
