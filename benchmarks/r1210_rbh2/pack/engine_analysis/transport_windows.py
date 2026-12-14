#!/usr/bin/env python3
"""Attribute the old S21R mover's observable signals using native client-exit log byte offsets."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import EFLAGS, OLD_MOVER_COUNTS, NATIVE_COUNTS
from transport import transport_kind

PHASES = ("W1", "W2", "crosses_w1_end")
FAULTS = ("failed_post", "failed_state", "edquot")
RANK_STATS = re.compile(rb"\[ATRIUM_SGL\]\s+(\S+)\s+stats\b.*?\bmover\b")
ERROR_REPLY = re.compile(r"NIXL WRITE to \S+: ERR\b")
CANDIDATE = (b'nixl', b'fail', b'post', b'poll', b'transfer_ended_err', b'check_xfer_state', b'disk quota exceeded')


def bounds(logs):
    paths = [*logs.glob("*_prefill_w*.out"), *logs.glob("*_decode_w*.out"), *(logs / "atrium").glob("rank-*.log")]
    return {str(p): p.stat().st_size for p in sorted(paths)}


def role(path):
    return "rank_log" if path.parent.name == "atrium" and path.name.startswith("rank-") else "worker_stdout"


def fault_of(raw):
    lower = raw.lower()
    if not any(token in lower for token in CANDIDATE):
        return None
    line = raw.decode("utf-8", "replace")
    if "Disk quota exceeded" in line:
        return "edquot"
    kind = transport_kind(line)
    if kind == "write_diagnostic" and ERROR_REPLY.search(line):
        return "failed_state"
    return kind if kind in FAULTS else None


def stats_of(raw):
    if b"[ATRIUM_SGL]" not in raw or b" stats " not in raw:
        return None
    m = RANK_STATS.search(raw)
    if not m:
        return None
    # The historical emitter prints only nonzero entries from mover.stats.
    # Only fields initialized in that dictionary are zero when omitted.
    values = dict.fromkeys(OLD_MOVER_COUNTS, 0)
    values.update((key, int(value)) for key, value in EFLAGS.findall(raw[m.end():].decode("utf-8", "replace")))
    return m[1].decode("utf-8", "replace"), values


def record_stats(stats, raw, offset):
    parsed = stats_of(raw)
    if parsed is None:
        return
    rank, values = parsed
    r = stats.setdefault(rank, {"samples": 0, "last": {}, "decreases": set()})
    for k, v in values.items():
        if k in r["last"] and v < r["last"][k]:
            r["decreases"].add(k)
        r["last"][k] = v
    r["samples"] += 1
    r["last_sample_byte"] = offset


def scan(path, first_end, last_end):
    events = {p: Counter() for p in PHASES}
    stats = {p: {} for p in PHASES}
    samples = defaultdict(list)
    offset = lineno = 0
    dangling = None
    with path.open("rb") as f:
        while offset < last_end:
            raw = f.readline(last_end - offset)
            if not raw:
                raise ValueError(f"{path} changed before the recorded W2 end at {last_end}")
            start, offset = offset, offset + len(raw)
            lineno += 1
            if not raw.endswith(b"\n"):
                dangling = {"byte_start": start, "bytes": len(raw)}
                break
            phase = "W1" if offset <= first_end else "W2" if start >= first_end else "crosses_w1_end"
            kind = fault_of(raw)
            if kind is not None:
                events[phase][kind] += 1
                bucket = samples[(phase, kind)]
                if len(bucket) < 3:
                    bucket.append({"line": lineno, "byte_start": start, "text": raw.decode("utf-8","replace").strip()[-600:]})
            record_stats(stats[phase], raw, start)
    detail = {"source": str(path), "kind": role(path), "w1_end_byte": first_end, "w2_end_byte": last_end,
              "counts": {p: dict(ev) for p,ev in events.items()},
              "examples": {f"{p}/{k}": v for (p,k),v in samples.items()}, "incomplete_w2_last_line": dangling}
    return detail,stats


def best_counter_sources(candidates):
    result = {}
    for rank, files in sorted(candidates.items()):
        # Never add a worker's mirrored sample to its own rank file.
        path, phases = max(files, key=lambda item: (
            sum(bool(item[1].get(p)) for p in ("W1","W2")), role(item[0]) == "rank_log",
            sum(v["samples"] for v in item[1].values())))
        a,b = phases.get("W1",{}),phases.get("W2",{})
        old,new = a.get("last",{}), b.get("last",{})
        decreases = a.get("decreases", set()) | b.get("decreases", set())
        keys = set(old) | set(new)
        deltas = {k:new[k]-old[k] if k in old and k in new and k not in decreases and new[k] >= old[k] else None for k in sorted(keys)}
        result[rank] = {"source": str(path), "w1_samples": a.get("samples",0), "w2_samples": b.get("samples",0),
                        "w1_last_byte": a.get("last_sample_byte"), "w2_last_byte": b.get("last_sample_byte"),
                        "w1_last_values": old, "w2_last_values": new, "w2_minus_w1_sampled": deltas,
                        "observed_decreases": sorted(decreases | {k for k in old.keys() & new.keys() if new[k]<old[k]})}
    return result


def read_ends(path):
    data = json.loads(path.read_bytes())
    if not isinstance(data,dict) or not data:
        raise ValueError(f"No file boundaries in {path}")
    if any(not Path(k).is_absolute() or type(v) is not int or v < 0 for k,v in data.items()):
        raise ValueError(f"Expected absolute log paths and nonnegative integer byte positions in {path}")
    return {Path(k):v for k,v in data.items()}


def report(w1,w2):
    first,last = read_ends(w1),read_ends(w2)
    counts = {p: {f: Counter() for f in ("rank_log","worker_stdout")} for p in PHASES}
    by_rank = defaultdict(list)
    detail, coverage = [], []
    for path in sorted(first.keys() | last.keys()):
        if not path.exists() or path not in last or last[path] < first.get(path,0) or path.stat().st_size < last[path]:
            coverage.append({"source":str(path),"status":"missing, truncated or absent from W2 boundary"})
            continue
        file, stats = scan(path, first.get(path,0), last[path])
        file["absent_at_w1_exit"] = path not in first
        detail.append(file)
        for p in PHASES:
            counts[p][role(path)].update(file["counts"][p])
        for rank in set().union(*(v.keys() for v in stats.values())):
            by_rank[rank].append((path,{p:s[rank] for p,s in stats.items() if rank in s}))
    ranks = best_counter_sources(by_rank)
    # Boot contains no earlier snapshots. The last W1 sample is the furthest observed cumulative value.
    rank_summary = {}
    for key in OLD_MOVER_COUNTS:
        w1_vals = [r["w1_last_values"].get(key) for r in ranks.values()]
        w2_vals = [r["w2_minus_w1_sampled"].get(key) for r in ranks.values()]
        rank_summary[key] = {"w1_sum_observed_rank_last":sum(v for v in w1_vals if v is not None),
                             "w1_ranks":sum(v is not None for v in w1_vals),
                             "w2_sum_observed_rank_delta":sum(v for v in w2_vals if v is not None),
                             "w2_ranks_with_adjacent_samples":sum(v is not None for v in w2_vals)}
    rows = {p:{where:{k:c[k] for k in FAULTS} for where,c in groups.items()} for p,groups in counts.items()}
    split = {k:{"w1_explicit_ranks":sum(k in v["w1_last_values"] for v in ranks.values()),
                "w2_explicit_ranks":sum(k in v["w2_last_values"] for v in ranks.values())} for k in NATIVE_COUNTS}
    return {"w1_file_ends":str(w1),"w2_file_ends":str(w2),"coverage_issues":coverage,"sources":detail,"line_counts":rows,
            "rank_counter_summary":rank_summary,"rank_cumulative":ranks,"native_counter_emission":split,
            "native_failed_post_count":None,"native_failed_state_count":None,"hit_accuracy_label":"pre-drain fix, not checkable",
            "scope":"W1 spans server boot through W1 exit. W2 spans the boundary through W2 exit, including warm-up. A complete line crossing the W1 byte boundary has its own group. Data appended after the W2 boundary are excluded.",
            "units":"Line counts can duplicate one operation across rank and stdout logs. Native transport post/state counts are unavailable on S21R. The sparse mover fields are sampled cumulative counts from one log per rank. A terminal sample can precede client exit, so the cumulative deltas are sample-to-sample."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    snap = modes.add_parser("bounds")
    snap.add_argument("--logs", required=True, type=Path)
    read = modes.add_parser("read")
    read.add_argument("--w1-ends",required=True,type=Path)
    read.add_argument("--w2-ends",required=True,type=Path)
    args = parser.parse_args()
    value = bounds(args.logs.resolve()) if args.mode == "bounds" else report(args.w1_ends,args.w2_ends)
    json.dump(value, sys.stdout, separators=(",",":"), allow_nan=False)
    print()
