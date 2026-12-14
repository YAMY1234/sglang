#!/usr/bin/env python3
"""Reduce one A/B arm on the cluster CPU, after the GPUs are released. Raw logs stay in place.

Adapted from ../l3-cache-ab-1201/bin/collect_arm.py (same window, cohort and hit definitions); the L3-helper
parts are replaced by the Atrium service and rank counters, and the idle-gap bins are the brief's five.
Usage: collect_arm.py --logs LOGS --out OUT.json --arm A|B --utc-offset=+HHMM [--traces traces.jsonl]
"""
import argparse
import ast
import collections
import csv
import datetime as dt
import gzip
import hashlib
import json
import pathlib
import re
import statistics
import subprocess
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?)")
BATCH = re.compile(r"#new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+).*?#running-req: (\d+), #queue-req: (\d+)"
                   r".*?input throughput \(token/s\): ([\d.]+)")
FULL_BATCH = 16384  # K25's prefill micro-batch budget in new tokens
FIELD = re.compile(r"#([a-z\-]+)-req: (\d+)")
BINS = [("0-60", 0, 60), ("60-120", 60, 120), ("120-300", 120, 300), ("300-600", 300, 600), ("600+", 600, float("inf"))]
# every Atrium counter that means something went wrong; a non-zero delta is reported, never hidden
FAULTS = ("retract", "fail", "lost", "timeout", "late", "mismatch", "missing", "refus", "abort", "giveup", "give_up",
          "degrad", "error", "dropped_req", "stale", "no_slots", "unlock_node_gone", "holds_flushed", "park_expired",
          "skipped", "leak", "hold_evicted", "self_drops", "no_room")  # store_skipped_busy / store_skipped_stuck / store_hold_leaked (service, 12-01)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return {"file": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def number(value):
    return float(value) if value not in (None, "", "None") else None


def proportion(n, d):
    return 100 * n / d if d else None


def pct(values, q):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


# Every number says which kind it is (local lead 12-01 13:3xZ, analysis/SOL.md): the official y of a 1,200 s arm is a
# window with the ramp; x 1.165 projects a full run; the 600-1,200 s segment x 0.975 does too; a 3,600 s arm's official
# y IS the full run (no factor). (The 0.954 factor is withdrawn.)
WINDOW, FULL = "1200s window", "3600s full run"
OFFICIAL_1200_TO_FULL, SEGMENT_TO_FULL = 1.165, 0.975
NO_HIT_TOKENS = 128  # a request with fewer cached tokens than this had no hit at all


def kind_of(duration_s):
    """3600s full run / 1200s window; any other window (12-02: 900 and 1,800 s mechanism arms, fitted windows) is
    labelled by its own length."""
    return FULL if duration_s >= 3600 else WINDOW if int(duration_s) == 1200 else f"{int(duration_s)}s window"


# the windows the driver runs (planned 900 / 1,200 / 1,800 / 3,600 s, or fitted in 300 s steps) and its warm-ups
# (10 requests per lane; ARIA_ITER_WARM=1 gives 2)
def window_ok(duration_s, warmup):
    return 900 <= duration_s <= 3600 and duration_s % 300 == 0 and warmup in (2, 10)


def official_kind(y, duration_s):
    """The official y with its label, and the full-run value: itself for a 3,600 s arm, x 1.165 for a 1,200 s one."""
    kind = kind_of(duration_s)
    if kind not in (FULL, WINDOW):  # no factor exists for other windows: a mechanism read, never projected
        return {"y_label": kind + " (official, ramp included; no full-run projection)", "y_full_run": None,
                "y_full_run_is": f"not projected: only a 1200s window has the {OFFICIAL_1200_TO_FULL} factor",
                "y_full_run_vs_k24_127513_pct": None, "y_full_run_vs_target_178518_pct": None}
    full = kind == FULL
    f = y if full else y * OFFICIAL_1200_TO_FULL
    return {"y_label": FULL + " (official)" if full else WINDOW + " (official, ramp included)",
            "y_full_run": f, "y_full_run_is": "the official number" if full else
            f"projected: 1200s window official x {OFFICIAL_1200_TO_FULL} (SOL.md 12-01 13:3xZ)",
            "y_full_run_vs_k24_127513_pct": 100 * (f / 127513 - 1),
            "y_full_run_vs_target_178518_pct": 100 * (f / 178518 - 1)}


def aggregate(rows):
    p = sum(r["prompt"] for r in rows)
    c = sum(r["cached"] for r in rows)
    nb = sum(r["nb"] for r in rows)
    return {"requests": len(rows), "prompt_tokens": p, "cached_tokens": c, "actual_token_hit_pct": proportion(c, p),
            "no_hit_share_pct": proportion(sum(1 for r in rows if (r["cached"] or 0) < NO_HIT_TOKENS), len(rows)),
            "dataset_hash_blocks": nb,
            "hash_send_order_ideal_hit_pct": proportion(sum(r["h_snd"] for r in rows), nb)}


TRACES = ("client/aarch64/hf/datasets--semianalysisai--cc-traces-weka-062126/snapshots/"
          "23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl")


def find_traces(logs):
    """The AgentX dataset of this cluster: <workspace>/runs/kimi31pro-<cluster>-1125-dfl2/<TRACES> on Hecate and Rhea,
    else any run of the workspace that has it (LHR's 12-01 runs); None when there is none."""
    text = str(logs)
    if "/runs/" not in text:
        return None
    runs = pathlib.Path(text.split("/runs/")[0]) / "runs"
    m = re.search(r"/runs/kimi31pro-(rhea|hecate)-", text)
    first = [runs / f"kimi31pro-{m[1]}-1125-dfl2" / TRACES] if m else []
    return next((p for p in first if p.exists()), None) or next(iter(sorted(runs.glob("*/" + TRACES))), None)


def client_or_none(logs, traces, outdir, lo, hi, gpus):
    """The client cohort needs the dataset and hash_replay.py (which needs the frontend log and aiperf's per-request
    export); without one of them the reduction goes on with "no hash replay" and the reason."""
    if traces is None or not pathlib.Path(traces).exists():
        return {"hash_replay": "none: no AgentX dataset found" + (f" at {traces}" if traces else "")}
    try:
        return client_summary(logs, traces, outdir, lo, hi, gpus)
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError, IndexError) as e:
        tail = ""
        log = outdir / "hash-replay.log"
        if log.exists():
            tail = log.read_text(errors="replace").strip().splitlines()[-1:] or ""
        return {"hash_replay": f"none: {type(e).__name__}: {e}"[:300] + (f"; log: {tail[0][:300]}" if tail else "")}


def client_summary(logs, traces, outdir, lo, hi, gpus):
    table = outdir / "hash-replay.tsv.gz"
    if not table.exists():
        with (outdir / "hash-replay.log").open("w") as log:
            subprocess.run([sys.executable, "-B", str(pathlib.Path(__file__).with_name("hash_replay.py")),
                            str(logs), str(traces), str(table)], stdout=log, stderr=log, check=True)
    numeric = ["start", "end", "turn", "depth", "cancel", "err", "prompt", "cached", "isl", "osl", "nb", "h_snd",
               "h_rdy", "h_w"]
    with gzip.open(table, "rt") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    groups = collections.defaultdict(list)
    for row in rows:
        for k in numeric:
            row[k] = number(row[k])
        groups[row["corr"]].append(row)
    for records in groups.values():
        previous = None
        for row in sorted(records, key=lambda r: r["start"]):
            row["gap"] = None
            if previous and row["turn"] == previous["turn"] + 1:
                row["gap"] = (row["start"] - previous["end"]) / 1e9
            previous = row
    valid = [r for r in rows if r["phase"] == "profiling" and not r["cancel"] and not r["err"] and r["prompt"]
             and r["cached"] is not None and r["nb"] is not None]
    selected = [r for r in valid if lo <= r["end"] / 1e9 < hi]
    returns = [r for r in selected if r["gap"] is not None and r["gap"] >= 0 and r["turn"] > 0]
    bins = [{"bin_s": label, **aggregate([r for r in returns if low <= r["gap"] < high])} for label, low, high in BINS]
    windows = []
    for start in range(0, int(hi - lo), 300):
        stop = min(hi, lo + start + 300)
        rr = [r for r in valid if lo + start <= r["end"] / 1e9 < stop]
        windows.append({"offset_s": start, "duration_s": stop - lo - start,
                        "y_completion_tokens_s_gpu": sum((r["isl"] or 0) + (r["osl"] or 0) for r in rr)
                        / (stop - lo - start) / gpus, **aggregate(rr)})
    # the comparison segment (lead 12-01, race F's practice): seconds 600-1200 of the window, against the same
    # segment of the other arm on the same cluster
    seg_lo, seg_hi = lo + 600, min(hi, lo + 1200)
    seg = [r for r in valid if seg_lo <= r["end"] / 1e9 < seg_hi]
    seg_returns = [r for r in returns if seg_lo <= r["end"] / 1e9 < seg_hi]
    segment = {"from_s": 600, "to_s": seg_hi - lo, **aggregate(seg),
               "y_completion_tokens_s_gpu": sum((r["isl"] or 0) + (r["osl"] or 0) for r in seg) / (seg_hi - seg_lo) / gpus
               if seg_hi > seg_lo else None,
               "label": "600-1200 s segment", "y_full_run_projected": None,
               "y_full_run_projected_basis": f"segment x {SEGMENT_TO_FULL} (SOL.md 12-01 13:3xZ)",
               "idle_bins": [{"bin_s": label, **aggregate([r for r in seg_returns if low <= r["gap"] < high])}
                             for label, low, high in BINS]}
    if segment["y_completion_tokens_s_gpu"]:
        segment["y_full_run_projected"] = segment["y_completion_tokens_s_gpu"] * SEGMENT_TO_FULL
    kind = kind_of(hi - lo)
    extra = {}
    if hi - lo > 1200:  # the run's phases: the ramp, the rest of a short arm's window, what only a longer run sees

        def phase(a, b):
            rr = [r for r in valid if lo + a <= r["end"] / 1e9 < min(hi, lo + b)]
            return {"from_s": a, "to_s": min(b, hi - lo), "label": kind + f", {a}-{b} s",
                    "y_completion_tokens_s_gpu": sum((r["isl"] or 0) + (r["osl"] or 0) for r in rr)
                    / (min(hi, lo + b) - lo - a) / gpus, **aggregate(rr)}
        late = [r for r in returns if r["end"] / 1e9 >= lo + 1200]
        extra = {"phases": [phase(0, 300), phase(300, 1200), phase(1200, int(hi - lo))],
                 "idle_bins_1200_end": [{"bin_s": label, **aggregate([r for r in late if low <= r["gap"] < high])}
                                        for label, low, high in BINS]}
    return {"cohort": f"successful profiling completions in the {int(hi - lo)} s phase window ({kind}); consecutive "
                      "turns of one correlation id for gaps",
            "kind": kind, "duration_s": hi - lo,
            "segment_600_1200": segment, **extra,
            "hit_definition": "cache-read / prompt usage tokens; ideal rates from the dataset's hash_ids replayed in "
                              "send order (content, never trace lengths)",
            "dataset": str(traces), "hash_replay": digest(table),
            "all": aggregate(selected), "continuations": aggregate(returns), "idle_bins": bins,
            "first_turns_and_unpaired": len(selected) - len(returns),
            "window_y_definition": f"sum(ISL + OSL) of the completion cohort / (interval seconds x {gpus} serving "
                                   "GPUs, the arm's own num_gpus); not the "
                                   "official aggregate",
            "windows_300s": windows}


SEGMENTS = ((0, 300), (300, 1200), (1200, None))  # of the window: ramp, the 1200s window's rest, a full run's rest


def by_segment(rows, span, fn):
    """rows: tuples whose first item is seconds since the window's start; fn(rows of one segment, its seconds)."""
    out = {}
    for a, b in SEGMENTS:
        b = span if b is None else min(b, span)
        if a < span:
            out[f"{a}-{int(b)} s"] = fn([x for x in rows if a <= x[0] < b], b - a)
    return out


def mean(values):
    return statistics.mean(values) if values else None


def prefill_segment(rows, seconds):  # rows: (t, new tokens, wall s, queue, full batch, bootstrap)
    new, wall = sum(x[1] for x in rows), sum(x[2] for x in rows)
    return {"batch_lines": len(rows), "new_tokens_per_s": new / seconds,
            "wall_us_per_new_token": 1e6 * wall / new if new else None,
            "full_batch_share_pct": proportion(sum(x[4] for x in rows), len(rows)),
            "batches_with_queue_share_pct": proportion(sum(1 for x in rows if x[3] > 0), len(rows)),
            "queue_mean": mean([x[3] for x in rows]), "bootstrap_mean": mean([x[5] for x in rows if x[5] is not None])}


def decode_segment(rows, seconds):  # rows: (t, running, KV usage, slots in use, prealloc, transfer, queue, retracted,
    #                                        gen tok/s, accept len)
    def col(i):
        return [x[i] for x in rows if len(x) > i and x[i] is not None]
    usage = col(2)
    # arm 2 (12-01 23:0xZ): output tokens/s per DP and the step it implies, per line running x accept len / gen tok/s
    # (tokens per decode step over tokens per second; lines with a running count, an accept len and gen > 0)
    steps = [1000.0 * x[1] * x[9] / x[8] for x in rows if len(x) > 9 and x[1] and x[9] and x[8]]
    return {"lines": len(rows), "running_mean": mean(col(1)), "kv_usage_mean": mean(usage),
            "gen_throughput_mean": mean(col(8)), "accept_len_mean": mean(col(9)), "step_ms_mean": mean(steps),
            "held_mean": mean([x[3] - x[1] for x in rows if x[1] is not None and x[3] is not None]),
            "kv_usage_p90": pct(usage, 0.90),
            "kv_usage_ge_095_share_pct": proportion(sum(1 for u in usage if u >= 0.95), len(usage)),
            "slots_in_use_mean": mean(col(3)), "slots_in_use_max": max(col(3), default=None),
            "prealloc_mean": mean(col(4)), "transfer_mean": mean(col(5)),
            "lines_with_queue_pct": proportion(sum(1 for v in col(6) if v > 0), len(col(6))),
            "lines_with_retracted": sum(1 for v in col(7) if v > 0), "retracted_max": max(col(7), default=None)}


def server_summary(logs, lo, hi, zone):
    prefill, decode, sources = {}, {}, []
    for file in sorted(logs.glob("*.out")):
        if not any(word in file.name for word in ("_prefill_w", "_decode_w")):
            continue
        ranks = collections.defaultdict(lambda: {"wall": 0.0, "new": 0, "cached": 0, "n": 0, "queue": [], "full": 0,
                                                 "fields": collections.defaultdict(list), "rows": []})
        dec = collections.defaultdict(lambda: {"running": [], "accept": [], "gen": [], "rows": [],
                                               "fields": collections.defaultdict(list)})
        for raw in file.open(errors="replace"):
            if "throughput" not in raw and "Decode batch" not in raw:
                continue
            line = ANSI.sub("", raw).strip()
            match = STAMP.search(line)
            if not match:
                continue
            t = dt.datetime.fromisoformat(match[1]).replace(tzinfo=zone).timestamp()
            if not lo <= t < hi:
                continue
            rank = re.search(r"\b(PP|DP)(\d+)\b", line[:60])
            key = rank[1] + rank[2] if rank else "unlabelled"
            if "_prefill_w" in file.name:
                b = BATCH.search(line)
                if b and float(b[6]) > 0:
                    r = ranks[key]
                    r["wall"] += int(b[2]) / float(b[6])
                    r["new"] += int(b[2])
                    r["cached"] += int(b[3])
                    r["n"] += 1
                    r["queue"].append(int(b[5]))
                    r["full"] += int(b[2]) >= 0.95 * FULL_BATCH
                    seen = dict(FIELD.findall(line))
                    for name, value in seen.items():
                        r["fields"][name].append(int(value))
                    r["rows"].append((t - lo, int(b[2]), int(b[2]) / float(b[6]), int(b[5]),
                                      int(b[2]) >= 0.95 * FULL_BATCH,
                                      int(seen["bootstrap"]) if "bootstrap" in seen else None))
            elif "Decode batch" in line:
                d = dec[key]
                running = re.search(r"#running-req: (\d+)", line)
                accept = re.search(r"accept len: ([\d.]+)", line)
                if running:
                    d["running"].append(int(running[1]))
                if accept:
                    d["accept"].append(float(accept[1]))
                gen = re.search(r"gen throughput \(token/s\): ([\d.]+)", line)
                if gen:
                    d["gen"].append(float(gen[1]))
                seen = dict(FIELD.findall(line))
                for name, value in seen.items():
                    d["fields"][name].append(int(value))
                usage = re.search(r"full token usage: ([\d.]+)", line)
                slots = re.search(r"mamba num: (\d+)", line)
                d["rows"].append((t - lo, int(running[1]) if running else None, float(usage[1]) if usage else None,
                                  int(slots[1]) if slots else None,
                                  *(int(seen[k]) if k in seen else None
                                    for k in ("prealloc", "transfer", "queue", "retracted")),
                                  float(gen[1]) if gen else None, float(accept[1]) if accept else None))
        sources.append(digest(file))
        for key, r in ranks.items():
            prefill[file.stem + "-" + key] = {
                "batch_lines": r["n"], "new_tokens": r["new"], "cached_tokens": r["cached"],
                "logged_batch_wall_s": r["wall"], "logged_wall_share_of_window_pct": proportion(r["wall"], hi - lo),
                "wall_us_per_new_token": 1e6 * r["wall"] / r["new"] if r["new"] else None,
                "new_tokens_per_batch_mean": r["new"] / r["n"] if r["n"] else None,
                "full_batch_share_pct": proportion(r["full"], r["n"]),
                "batches_with_queue_share_pct": proportion(sum(1 for q in r["queue"] if q > 0), len(r["queue"])),
                "req_fields_mean": {k: statistics.mean(v) for k, v in r["fields"].items()},
                "by_segment": by_segment(r["rows"], hi - lo, prefill_segment),
                "definition": "wall = sum(new tokens / logged input throughput) over the window's batch lines (the "
                              "log's own interval between batches, idle gaps included, so it sums to the window "
                              "when batches never stop); load is read from wall us per new token (K25 rig at full "
                              "batches: 8.0), the share of full batches (>= 95 % of 16,384 new tokens) and the share "
                              "of batches formed with requests still queued; '#bootstrap-req' = requests waiting "
                              "for their decode slot"}
        for key, d in dec.items():
            decode[file.stem + "-" + key] = {
                "log_intervals": len(d["running"]),
                "running_mean": statistics.mean(d["running"]) if d["running"] else None,
                "running_p10": pct(d["running"], 0.10), "running_p90": pct(d["running"], 0.90),
                "accept_len_mean": statistics.mean(d["accept"]) if d["accept"] else None,
                "gen_throughput_mean": statistics.mean(d["gen"]) if d["gen"] else None,
                "req_fields_mean": {k: statistics.mean(v) for k, v in d["fields"].items()},
                "share_of_intervals_with_queue_pct": proportion(sum(1 for v in d["fields"].get("queue", []) if v > 0),
                                                                len(d["fields"].get("queue", []))),
                "whole_window": decode_segment(d["rows"], hi - lo),
                "by_segment": by_segment(d["rows"], hi - lo, decode_segment),
                "definition": "from the decode batch log lines in the window; '#queue-req > 0' = requests waiting "
                              "for a decode slot at that sample; kv_usage = 'full token usage' of the decode KV "
                              "pool, slots_in_use = 'mamba num' (running + requests holding a slot before they "
                              "decode: prealloc + in transfer); held = slots_in_use - running per line; step_ms = "
                              "1000 x running x accept len / gen throughput per line"}
    return {"prefill_ranks": prefill, "decode": decode, "sources": sources}


def atrium_summary(logs, lo, hi):
    """Service counters (JSON lines of --stats-file) as window deltas, plus every rank / arena log line that names a
    fault. Arm A has no Atrium directory: returns {"present": False}."""
    base = logs / "atrium"
    if not base.is_dir():
        return {"present": False}
    samples = []
    stats = base / "service.stats"
    if stats.exists():
        for raw in stats.open(errors="replace"):
            try:
                d = json.loads(raw)
            except ValueError:
                continue
            if isinstance(d, dict):
                t = d.get("t") or d.get("time") or d.get("wall")
                if isinstance(t, (int, float)):
                    samples.append((float(t), d))
    out = {"present": True, "stats_samples": len(samples)}

    def flat(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from flat(v, prefix + k + ".")
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                yield prefix + k, v

    a = [s for s in samples if s[0] <= lo]
    b = [s for s in samples if s[0] <= hi]
    if samples:
        last = dict(flat(samples[-1][1]))
        out["last"] = last
        out["faults_whole_run"] = {k: v for k, v in last.items() if v and any(w in k.lower() for w in FAULTS)}
    if a and b:
        v0, v1 = dict(flat(a[-1][1])), dict(flat(b[-1][1]))
        delta = {k: v1[k] - v0[k] for k in v0.keys() & v1.keys()}
        out["window_delta"] = {k: v for k, v in delta.items() if v}
        out["faults_in_window"] = {k: v for k, v in delta.items() if v and any(w in k.lower() for w in FAULTS)}
    words = collections.Counter()
    examples = {}
    for file in sorted(list(base.glob("*.log")) + list(logs.glob("*service_atrium-*.out"))):
        for raw in file.open(errors="replace"):
            low = raw.lower()
            for w in ("traceback", "error", "failed", "retract", "lost", "timeout", "mismatch", "degrad", "refus"):
                if w in low:
                    words[w] += 1
                    examples.setdefault(w, file.name + ": " + raw.strip()[:300])
    out["log_fault_words"] = dict(words)
    # stage 0's own counters (prefill.py, printed by each prefill worker: '... ATRIUM_SGL P stage 0 stats {...}'): the
    # holds it cut itself (self_drops) and for lack of device room (no_room, no_room_drops) are never stored
    stage0 = {}
    for file in sorted(logs.glob("*_prefill_w*.out")):
        last = None
        for raw in file.open(errors="replace"):
            if "ATRIUM_SGL P stage 0 stats {" in raw:
                last = raw
        if last:
            try:
                d = ast.literal_eval(last[last.index("{"):last.index("}") + 1])  # (' relay sent=..' follows)
                stage0[file.stem] = {k: d.get(k) for k in ("holds", "self_drops", "no_room", "no_room_drops")}
            except (ValueError, SyntaxError):
                stage0[file.stem] = "unparsed"
    out["stage0_last"] = stage0
    out["faults_whole_run"] = {**out.get("faults_whole_run", {}), **{
        f"stage0.{w}.{k}": v for w, d in stage0.items() if isinstance(d, dict) for k, v in d.items()
        if k != "holds" and v}}
    out["log_fault_examples"] = examples
    return out


MEM = re.compile(r"^MEM (\S+) (\S+) (proc|node) (.*)$")


def mem_parse(text):
    """drive_ab.py's sampler lines -> [{t, host, kind, pid?, name?, <field>_kb...}] (unparseable lines skipped)."""
    out = []
    for line in text.splitlines():
        m = MEM.match(line.strip())
        if not m:
            continue
        try:
            t = dt.datetime.strptime(m[1], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
        except ValueError:
            continue
        f = dict(re.findall(r"(\w+)=(\S+)", m[4]))
        row = {"t": t, "host": m[2], "kind": m[3]}
        for k, v in f.items():
            row[k] = int(v) if v.isdigit() else v
        out.append(row)
    return out


def mem_growth(rows, lo=None, hi=None):
    """Per scheduler process (host, pid): first and last RSS and GiB per minute over the samples in [lo, hi] (and over
    its last 3 samples); per node: AnonPages the same way."""
    rows = [r for r in rows if (lo is None or r["t"] >= lo) and (hi is None or r["t"] <= hi)]

    def slope(series, field):
        if len(series) < 2 or series[-1]["t"] <= series[0]["t"]:
            return None
        return (series[-1][field] - series[0][field]) / 2 ** 20 / ((series[-1]["t"] - series[0]["t"]) / 60)
    procs, nodes = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        if r["kind"] == "proc" and isinstance(r.get("rss_kb"), int):
            procs[(r["host"], r.get("pid"))].append(r)
        elif r["kind"] == "node" and isinstance(r.get("anon_kb"), int):
            nodes[r["host"]].append(r)
    p = [{"host": h, "pid": pid, "name": v[-1].get("name"), "samples": len(v), "rss_first_kb": v[0]["rss_kb"],
          "rss_last_kb": v[-1]["rss_kb"], "rss_gib_per_min": slope(v, "rss_kb"),
          "rss_gib_per_min_last3": slope(v[-3:], "rss_kb")} for (h, pid), v in sorted(procs.items(), key=str)]
    n = [{"host": h, "samples": len(v), "anon_first_kb": v[0]["anon_kb"], "anon_last_kb": v[-1]["anon_kb"],
          "anon_gib_per_min": slope(v, "anon_kb"), "memavail_last_kb": v[-1].get("memavail_kb"),
          "cgroup_current_last": v[-1].get("cgroup_current")} for h, v in sorted(nodes.items())]
    worst_p = max((x for x in p if x["rss_gib_per_min"] is not None), key=lambda x: x["rss_gib_per_min"],
                  default=None)
    worst_n = max((x for x in n if x["anon_gib_per_min"] is not None), key=lambda x: x["anon_gib_per_min"],
                  default=None)
    return {"processes": p, "nodes": n, "worst_process": worst_p, "worst_node": worst_n}


def memory_summary(logs, lo, hi):
    """The prefill nodes' memory over the window, from drive_ab.py's sampler log (<remote_dir>/atr-mem.log, or
    <logs>/atr-mem.log from runs before 12-01 08:46Z)."""
    path = logs / "atr-mem.log"
    if not path.exists():  # since 12-01 08:46Z the sampler starts with the step and writes to <remote_dir>
        path = logs.parents[2] / "atr-mem.log" if len(logs.parents) > 2 else path
    if not path.exists():
        return {"present": False}
    return {"present": True, "source": digest(path), "window": mem_growth(mem_parse(path.read_text(errors="replace")),
                                                                         lo, hi)}


def launch_record(logs):
    """Which host ran which rank (drive_ab.py's overlap step, <logs>/atr-ranks.txt: 'RANKS <host> | pid, name, MiB'),
    roles and worker indexes from the worker log names (<host>_<role>_w<i>.out), and every ppdiag file
    (ppdiag/fwd-pp<rank>-<pid>.csv) with the host whose GPU process had that pid."""
    role = {}
    for f in logs.glob("*.out"):
        m = re.fullmatch(r"(.+?)_(prefill|decode)_w(\d+)", f.stem)
        if m:
            role[m[1]] = (m[2], int(m[3]))
    path = logs / "atr-ranks.txt"
    if not path.exists():
        return {"present": False, "roles_from_logs": {h: list(r) for h, r in sorted(role.items())}}
    rows, ended = [], set()
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"RANKS (\S+) \| (\d+), ([^,]+), (.*)$", line.strip())
        if m:
            name = m[3].strip()
            # prefill sglang::scheduler_PP<n>, decode sglang::scheduler_DP<d>_TP<t>_EP<e> (real names, 12-01)
            rank = re.search(r"PP\d+|DP\d+(?:_TP\d+)?(?:_EP\d+)?|TP\d+", name)
            r, w = role.get(m[1], (None, None))
            rows.append({"role": r, "worker": w, "host": m[1], "rank": rank[0] if rank else None,
                         "pid": int(m[2]), "process": name, "used_memory": m[4].strip()})
        m = re.match(r"RANKS_END (\S+)", line.strip())
        if m:
            ended.add(m[1])
    by_pid = {r["pid"]: r["host"] for r in rows}
    ppdiag = []
    for f in sorted((logs / "ppdiag").glob("fwd-pp*-*.csv")):
        m = re.fullmatch(r"fwd-pp(\d+)-(\d+)", f.stem)
        if m:
            ppdiag.append({"file": f.name, "pp_rank": int(m[1]), "pid": int(m[2]), "host": by_pid.get(int(m[2]))})
    return {"present": True, "source": digest(path), "hosts_answered": sorted(ended),
            "role_hosts_missing": sorted(set(role) - ended), "ranks": sorted(rows, key=lambda r: (
                r["role"] or "", r["worker"] if r["worker"] is not None else -1, r["host"], r["rank"] or "")),
            "ppdiag": ppdiag, "ppdiag_without_host": sum(1 for x in ppdiag if x["host"] is None)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--traces", type=pathlib.Path)
    parser.add_argument("--utc-offset", required=True, help="the image's date +%%z, recorded at step 0")
    parser.add_argument("--any-window", action="store_true", help="test only: accept a run that is not the 1200 s arm")
    args = parser.parse_args()
    offset = args.utc_offset
    assert re.fullmatch(r"[+-]\d{4}", offset)
    sign = -1 if offset.startswith("-") else 1
    zone = dt.timezone(sign * dt.timedelta(hours=int(offset[1:3]), minutes=int(offset[3:5])))
    logs = args.logs
    artifact = logs / "agentic/aiperf_artifacts/profile_export_aiperf.json"
    data = json.loads(artifact.read_text())
    phase = next(p for p in data["input_config"]["phases"] if p["kind"] == "profiling")
    assert args.any_window or window_ok(phase["duration"], phase["warmup_requests_per_lane"]), phase
    parsed = dt.datetime.fromisoformat(data["start_time"])
    lo = (parsed if parsed.tzinfo else parsed.replace(tzinfo=zone)).timestamp()
    hi = lo + phase["duration"]
    outdir = args.out.parent / "atrium-ab-reduction"
    outdir.mkdir(exist_ok=True)
    if args.traces is None:
        args.traces = find_traces(logs)
    official_path = sorted(logs.glob("agentx_c*.json"))[0]
    official = json.loads(official_path.read_text())
    gpus = official["num_gpus"]  # the arm's own serving GPUs: 40 for 24P+16D, 32 for 16P+16D (arm L / LA), 68 for 40P+28D
    # the lane counts of the driver's arms (FS1250's reduction failed here at its end, 12-01 19:33Z: 1250 was missing;
    # the c900 hour's, 12-02 11:54Z: 900 was missing, so a range now)
    conc = official["conc"]
    assert args.any_window or ((800 <= conc <= 1300 or conc == 2300) and gpus in (32, 40, 68)), (conc, gpus)
    metrics = official["request_metrics"]
    latency = metrics["latency"]
    y = metrics["throughput"]["per_gpu"]["total_tput_tps"]
    result = {"arm": args.arm,
              "created_utc": subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], text=True).strip(),
              "window": {"source": digest(artifact), "start_epoch_s": lo, "end_epoch_s": hi,
                         "duration_s": phase["duration"], "label": kind_of(phase["duration"]),
                         "image_utc_offset": offset,
                         "kind": f"non-counted, {phase['duration']} s, warm-up "
                                 f"{phase.get('warmup_requests_per_lane')} requests per lane"},
              "official": {"source": digest(official_path), "y": y, "num_gpus": gpus, "x": latency["full_response_intvty"]["p90"],
                           "ttft_p90_s": latency["ttft"]["p90"], "itl_p90_s": latency["itl"]["p90"],
                           "conc": official["conc"],
                           **official_kind(y, phase["duration"])},
              "client": client_or_none(logs, args.traces, outdir, lo, hi, gpus),
              "server": server_summary(logs, lo, hi, zone),
              "atrium": atrium_summary(logs, lo, hi),
              "launch_record": launch_record(logs),
              "memory": memory_summary(logs, lo, hi)}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("REDUCED", args.arm, args.out)


if __name__ == "__main__":
    main()
