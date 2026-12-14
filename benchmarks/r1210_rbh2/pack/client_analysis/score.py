#!/usr/bin/env python3
"""Score S21R replay from native client outputs and prepare a lightweight turn ledger."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import re


DURATION = 3600
GPUS = 32
NS = 10**9
SCALES = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}


def open_data(path, mode="rb"):
    return gzip.open(path, mode) if path.suffix == ".gz" else path.open(mode)


def get_json(path):
    with open_data(path) as src:
        return json.load(src)


def file_hash(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else stream_hash(src)


def stream_hash(src):
    hash_ = hashlib.sha256()
    for block in iter(lambda: src.read(1 << 20), b""):
        hash_.update(block)
    return hash_.hexdigest()


def write_json(path, data):
    part = path.with_name(path.stem + ".part" + path.suffix)
    with open_data(part, "wt") as dst:
        json.dump(data, dst, separators=(",", ":"), allow_nan=False)
        dst.write("\n")
    part.replace(path)


def quantile(sorted_values, fraction):
    if not sorted_values:
        return None
    index = fraction * (len(sorted_values) - 1)
    lower = math.floor(index)
    return sorted_values[lower] + (index - lower) * (sorted_values[math.ceil(index)] - sorted_values[lower])


def measure(rows, span):
    # Compact turns: stream, turn, duration-relative end in nanoseconds, ISL, OSL, TTFT s, cached tokens.
    lat = sorted(r[5] for r in rows if r[5] is not None)
    hit_rows = [r for r in rows if r[6] is not None]
    prompt = sum(r[3] for r in rows)
    output = sum(r[4] for r in rows)
    hit_prompt = sum(r[3] for r in hit_rows)
    return dict(completions=len(rows), span_s=span, prompt_tokens=prompt, output_tokens=output,
                total_tok_s_gpu=(prompt + output) / span / GPUS, ttft_samples=len(lat),
                ttft_p50_s=quantile(lat, .50), ttft_p90_s=quantile(lat, .90), ttft_p99_s=quantile(lat, .99),
                hit_samples=len(hit_rows), known_hit_input_tokens=hit_prompt,
                token_hit_pct=100 * sum(r[6] for r in hit_rows) / hit_prompt if hit_prompt else None)


def phase_receipt(path):
    lines = []
    for line in path.read_text(errors="replace").splitlines():
        if re.search(r'Phase (warmup \(warmup\)|profiling \(profiling\)) (started|sending complete|complete) \|', line):
            lines.append(line)
    stats = {}
    for line in lines:
        key = re.search(r"Phase (warmup|profiling) \(\w+\) (started|sending complete|complete)", line).groups()
        key = "_".join(key).replace(" ", "_")
        if key in stats:
            raise ValueError("Multiple phase markers for " + key)
        req = line.split("| sessions:")[0]
        stats[key] = {k: int(v.replace(",", "")) for k,v in re.findall(r"(?:\b)(sent|completed|cancelled|errors|in_flight)=([\d,]+)", req)}
        target = re.search(r"target: ([\d.,]+)( requests|s duration)", line)
        if target:
            stats[key]["target"] = float(target[1].replace(",", ""))
    return dict(source=str(path), sha256=file_hash(path), markers=lines, stats=stats)


def raw_rows(path):
    with open_data(path) as src:
        for raw in src:
            if not raw.endswith(b"\n"):
                raise ValueError("Unterminated line in AIPerf export")
            row = json.loads(raw)
            m, md = row.get("metrics") or {}, row["metadata"]
            def val(key):
                item = m.get(key)
                return item.get("value") if isinstance(item, dict) else item
            ttft = val("time_to_first_token")
            if ttft is not None:
                ttft *= SCALES[m["time_to_first_token"]["unit"]]
            error = row.get("error") or md.get("error")
            category = (error.get("type") or error.get("code") or "unspecified") if isinstance(error, dict) else type(error).__name__ if error else None
            yield (md["benchmark_phase"], md.get("root_correlation_id") or md["x_correlation_id"],
                   md["source_trace_id"], md["conversation_id"], md["turn_index"],
                   md.get("request_start_ns"), md.get("request_end_ns"), val("input_sequence_length"),
                   val("output_sequence_length"), ttft, val("usage_prompt_cache_read_tokens"),
                   bool(md.get("was_cancelled")), category)


def optional_number(value, convert):
    return convert(value) if value != "" else None


def historical_rows(path):
    with gzip.open(path, "rt") as src:
        for r in csv.DictReader(src, delimiter="\t"):
            yield (r["phase"], r["root"] or r["corr"], r["trace"], r["conv"], int(r["turn"]),
                   int(r["start"]), int(r["end"]), optional_number(r["isl"], int), optional_number(r["osl"], int),
                   optional_number(r["ttft"], lambda v: float(v) / 1000), optional_number(r["cached"], int),
                   r["cancel"] != "0", "exported error" if r["err"] != "0" else None)


def group_rows(rows):
    counts, errors, trees = Counter(), Counter(), {}
    first_send, last_end = None, None
    for phase, root, trace, conv, turn, start, end, inp, out, ttft, cached, cancelled, error in rows:
        counts[phase] += 1
        if phase not in ("warmup", "profiling"):
            continue
        if error:
            errors[phase + "/" + str(error)] += 1
            counts[phase + "_error"] += 1
        if cancelled:
            counts[phase + "_cancel"] += 1
        if not root or conv.split("::",1)[0] != trace:
            raise ValueError("Missing or inconsistent source trace or root")
        tree = trees.setdefault(root, dict(trace=trace, warm=[], turns=[], first=None, earliest=None))
        if trace != tree["trace"]:
            raise ValueError("Root maps to multiple traces " + root)
        if start is not None:
            tree["earliest"] = min(start, tree["earliest"] or start)
        if phase == "warmup":
            tree["warm"].append((conv, turn))
            continue
        if start is not None and (tree["first"] is None or start < tree["first"][0]):
            tree["first"] = [start, inp, cached]
        if error or cancelled:
            continue
        if any(value is None for value in (start, end, inp, out)):
            counts["unusable_profiling"] += 1
            continue
        if end < start or min(inp, out) < 0:
            raise ValueError("Invalid timing or token count")
        first_send = min(start, first_send or start)
        last_end = max(end, last_end or end)
        tree["turns"].append([conv.split("::", 1)[-1], turn, end, inp, out, ttft, cached])
    if first_send is None or last_end <= first_send:
        raise ValueError("No successful profiling span")
    return counts, errors, trees, first_send, last_end


def make_ledger(trees, t0):
    groups = defaultdict(list)
    for root, tree in trees.items():
        warm = sorted(tree["warm"])
        sig = hashlib.sha256(json.dumps(warm, separators=(",",":")).encode()).hexdigest()[:16] if warm else None
        groups[(tree["trace"], sig)].append((tree["earliest"], root))
    ledger = {}
    duplicate_groups = {}
    for (trace,sig), group in sorted(groups.items(), key=lambda g: (g[0][0], str(g[0][1]))):
        base = trace + ("/W" + sig + "-" if sig else "/R")
        if len(group) > 1:
            duplicate_groups[base] = len(group)
        for index, (_,root) in enumerate(sorted(group), 1):
            tree = trees[root]
            first = tree["first"]
            if first and not t0 <= first[0] < t0 + DURATION * NS:
                first = None
            turns = tree["turns"]
            if len(set((r[0],r[1]) for r in turns)) != len(turns):
                raise ValueError("Duplicate child stream/turn in tree " + root)
            for r in turns:
                r[2] -= t0
            ledger[base + f"{index:02}"] = dict(root=root, warm=len(tree["warm"]), first=first, turns=turns)
    return ledger, duplicate_groups


def artifact(logs, name):
    base = logs/"agentic/aiperf_artifacts"
    roots = [base, *sorted(p for p in base.iterdir() if p.is_dir() and not p.is_symlink())]
    matches = [p for folder in roots for p in (folder/name, folder/(name + ".gz")) if p.is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} in {base}, found {matches}")
    return matches[0]


def exact_t0(aggregate_start, first_send):
    stamp = datetime.fromisoformat(aggregate_start.replace("Z","+00:00"))
    if stamp.tzinfo is None:
        wall = stamp.replace(tzinfo=timezone.utc).timestamp()
        stamp_s = wall + round((first_send / NS - wall)/3600)*3600
    else:
        stamp_s = stamp.timestamp()
    if abs(first_send / NS - stamp_s) >= 10:
        raise ValueError("AIPerf phase clock differs from first profiling send by >=10 s")
    # The AIPerf aggregate stores its start_time at microsecond precision.
    return round(stamp_s * 1e6)*1000


def score(args):
    if args.logs:
        raw = artifact(args.logs, "profile_export.jsonl")
        aiperf_path = artifact(args.logs, "profile_export_aiperf.json")
        aiperf = get_json(aiperf_path)
        agg_files = sorted(args.logs.glob("agentx_c*.json"))
        if len(agg_files) != 1:
            raise ValueError(f"Expected one native AgentX aggregate, found {agg_files}")
        native_path = agg_files[0]
        rows = raw_rows(raw)
        native = get_json(native_path)
        phase = aiperf["input_config"]["phases"]
        benchmark = args.logs/"benchmark.out"
        start_time = aiperf["start_time"]
        submission = aiperf.get("metadata", {})
        config = aiperf["input_config"]
    else:
        raw = args.historical_tsv
        native_path, aiperf_path = args.native, args.hour_gap
        native, old = get_json(native_path), get_json(aiperf_path)
        rows = historical_rows(raw)
        aiperf = old["aggregate"]
        phase, start_time = aiperf["phases"], aiperf["start_time"]
        config, submission = aiperf, {}
        benchmark = args.benchmark
    counts, errors, trees, first_send, last_end = group_rows(rows)
    t0 = exact_t0(start_time, first_send)
    ledger, duplicates = make_ledger(trees, t0)
    all_rows = [r for tree in ledger.values() for r in tree["turns"]]
    span = (last_end-first_send)/NS
    all_m = measure(all_rows, span)
    six = [measure([r for r in all_rows if lo*NS <= r[2] < (lo+600)*NS],600) for lo in range(0,DURATION,600)]
    strict = measure([r for r in all_rows if 0 <= r[2] < DURATION*NS], DURATION)
    phase_log = phase_receipt(benchmark)
    nca = native["request_accounting"]
    rate = native["request_metrics"]["throughput"]
    lat = native["request_metrics"]["latency"]["ttft"]
    warm = phase_log["stats"].get("warmup_complete", {})
    target = phase_log["stats"].get("warmup_started", {}).get("target")
    prof = phase_log["stats"].get("profiling_complete", {})
    p = phase[0]
    expected_conc = 1024 if args.logs else 960
    checks = {
        "client_phase": p.get("concurrency") == expected_conc and p.get("duration") == DURATION and
            p.get("warmup_requests_per_lane") == 10 and p.get("timing_mode") == "agentic_replay",
        "serving_shape": native["conc"] == expected_conc and native["num_gpus"] == GPUS and
            native["num_prefill_gpu"] == native["num_decode_gpu"] == 16,
        "client_seed": [ds.get("random_seed") for ds in config["datasets"]] == [42],
        "warmup": target == warm.get("completed") == counts.get("warmup") == nca.get("records_warmup_dropped")
            and warm.get("errors") == warm.get("cancelled") == 0,
        "profiling_completed": prof.get("completed") == len(all_rows) and
            phase_log["stats"].get("profiling_started", {}).get("target") == DURATION,
        "native_completion_count": native["num_requests_successful"] == len(all_rows),
        "native_record_count": nca["records_total"] == counts["profiling"] + counts["warmup"],
        "native_success_span": abs(span - rate["duration_seconds"]) < .00002,
        "native_official_score": abs(rate["per_gpu"]["total_tput_tps"] - all_m["total_tok_s_gpu"]) < .0001,
        "native_ttft_p90": abs(all_m["ttft_p90_s"] - lat["p90"]) < .00002,
        "window_totals": strict["completions"] == sum(w["completions"] for w in six) and all(
            strict[key] == sum(w[key] for w in six) for key in ("prompt_tokens","output_tokens")),
    }
    if args.logs:
        checks["scenario"] = config.get("scenario") == "inferencex-agentx-mvp" and not config.get("unsafe_override")
        checks["native_submission_valid"] = submission.get("submission_valid") is True
    firsts = [t["first"] for t in ledger.values() if t["first"]]
    result = dict(t0_ns=t0, t0_utc=datetime.fromtimestamp(t0/NS,timezone.utc).isoformat(),
        run=args.label, input_source=str(raw), input_sha256_file=file_hash(raw),
        aggregate_source=str(native_path), aggregate_sha256_file=file_hash(native_path), native=rate,
        aiperf_source=str(aiperf_path), aiperf_sha256_file=file_hash(aiperf_path), phase=phase,
        seed=[ds.get("random_seed") for ds in config["datasets"]], submission=submission,
        checks=checks, benchmark=phase_log, exported_records=dict(counts), exported_errors=dict(errors),
        native_accounting=nca, first_start_ns=first_send, last_end_ns=last_end,
        official=all_m, configured_3600=measure(all_rows,DURATION), exact_hour=strict, windows=six,
        first_timed_turn=dict(total=len(firsts), known_hit=sum(f[2] is not None for f in firsts),
            zero_hit=sum(f[2] == 0 for f in firsts),
            with_warmup_but_no_first=sum(t["warm"] > 0 and t["first"] is None for t in ledger.values())),
        physical_roots=len(ledger), duplicate_group_sizes=duplicates)
    args.output.mkdir(exist_ok=True,parents=True)
    write_json(args.output/(args.label+".json"), result)
    write_json(args.output/(args.label+"-turns.json.gz"), ledger)
    print(json.dumps(dict(run=args.label, checks=checks, roots=len(ledger), y=all_m["total_tok_s_gpu"])))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--logs", type=Path)
    source.add_argument("--historical-tsv", type=Path)
    ap.add_argument("--native", type=Path)
    ap.add_argument("--hour-gap", type=Path)
    ap.add_argument("--benchmark", type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--output", type=Path, required=True)
    raise SystemExit(score(ap.parse_args()))
