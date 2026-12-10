"""Small shared readers for the engine-owned r1210 route counters."""
import datetime as dt
import gzip
import json
from pathlib import Path


def epoch(value):
    if isinstance(value, (int, float)):
        return float(value)
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def log_files(root):
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and
                  p.suffix in (".log", ".out", ".err", ".jsonl", ".gz") and
                  "aiperf_artifacts" not in str(p))


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace") as stream:
        yield from stream


def engine_records(root):
    out, seen = [], set()
    for path in log_files(root):
        for line in lines(path):
            if "[k31-r1210] " not in line:
                continue
            try:
                row, _ = json.JSONDecoder().raw_decode(line.split("[k31-r1210] ", 1)[1])
                key = (row.get("ctl"), row.get("pid"), row.get("stage"), row.get("arm"),
                       row.get("forward_id"), row.get("event"), row.get("utc"))
                if key in seen:
                    continue
                seen.add(key)
                row["epoch"] = epoch(row["utc"])
                row["source"] = str(path)
                out.append(row)
            except (ValueError, KeyError, TypeError):
                continue
    return sorted(out, key=lambda row: row["epoch"])


def accuracy_evidence(records, arm, controls, h8, aliases=None):
    evidence, reasons = [], []
    rows = [r for r in records if r.get("arm") == "accuracy-" + arm]
    for group, ctl in enumerate(controls, 1):
        for stage in range(8):
            found = [r for r in rows if (aliases or {}).get(r.get("ctl"), r.get("ctl")) == ctl and r.get("stage") == stage]
            actual = [r for r in found if r.get("event") in ("STAT", "END_ARM")]
            if not actual:
                reasons.append(f"group{group}/PP{stage}: no completed-forward counters")
                continue
            pids = sorted({r["pid"] for r in actual})
            if len(pids) != 1:
                reasons.append(f"group{group}/PP{stage}: worker restarted (pids {pids})")
            if any(bool(r.get("h8")) != h8 or r.get("indexer", "") != "" for r in found):
                reasons.append(f"group{group}/PP{stage}: effective switches differ from requested H8-only setting")
            last = max(actual, key=lambda r: r["counts"].get("forwards", 0))
            c = last["counts"]
            selected = "h8_calls" if h8 else "trtllm_calls"
            other = "trtllm_calls" if h8 else "h8_calls"
            if c.get(selected, 0) <= 0 or c.get(other, 0) != 0:
                reasons.append(f"group{group}/PP{stage}: route counts {selected}={c.get(selected)} {other}={c.get(other)}")
            evidence.append({"group": group, "stage": stage, "pid": last["pid"], "counts": c,
                             "h8": last["h8"], "indexer": last.get("indexer"), "source": last["source"]})
    return evidence, reasons
