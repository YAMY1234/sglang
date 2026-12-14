"""Classify line evidence from worker stdout, rank logs and fatal reason files."""
from collections import Counter
from datetime import datetime, timezone
import re

EXPECTED_WARNING = "NIXL 1.5.1: a failed post's NIXL_ERR_NOT_FOUND is treated as may-have-sent (checked for 1.5.2)"
WARNING_FRAGMENT = "is treated as may-have-sent"
POST = re.compile(r"NIXL (?:READ|WRITE) of \d+ rows failed (?:once NIXL had it|to start)|failed[ _-]+post|post(?:XferReq)?[ _-]+(?:failed|raised|returned[ _]ERR)|reason=(?:native_post|counter_post_exception)|reason=unquiet_\w*post", re.I)
STATE = re.compile(r"(?:failed[ _-]+(?:state|poll)|state[ _-]+failed|transfer_ended_ERR|reason=counter_poll_exception|check_xfer_state.*(?:ERR|fail))", re.I)
NOT_FOUND = re.compile(r"NOT_FOUND|nixlNotFoundError", re.I)
RELEVANT = re.compile(r"NIXL (?:READ|WRITE) of \d+ rows failed|not_found|nixlnotfound|post(?:ed|xferreq)?[ _-]+(?:failed|raised|returned)|failed[ _-]+(?:post|state|poll)|native_post|counter_post_exception|unquiet_\w*post|state[ _-]+failed|transfer_ended_ERR|counter_poll_exception|check_xfer_state|native (?:counter )?poster:|ATRIUM_NIC drain|NIXL WRITE to|is uncertain \(status bits", re.I)
ROLE = re.compile(r"_(prefill|decode)_w(\d+)\.(out|err)$")
PP = re.compile(r"\bPP(\d+)\b")
TP = re.compile(r"\bTP(\d+)\b")
MEMBER = re.compile(r"\bmember=(\d+)\b")


def rank_of(path, line, registered):
    if path.name.startswith("rank-") and path.suffix == ".log":
        return path.stem[5:]
    role = ROLE.search(path.name)
    if not role:
        return None
    host = path.name.split("_")[0]
    pp, tp = PP.search(line), TP.search(line)
    ids = [name for name, r in registered.items() if r["host"] == host]
    if role[1] == "prefill" and pp:
        return next((n for n in ids if n.endswith(".pp" + pp[1])), f"P{role[2]}.pp{pp[1]}")
    if role[1] == "decode" and tp:
        # Each host runs one four-rank attention-DP group and its own four ranks' gen names.
        member = int(tp[1]) % 4
        return next((n for n in ids if registered[n]["member"] == member), f"{host}.gen.{member}")
    return next((n for n in ids if n in line), None)


def transport_kind(line):
    if "NIXL Python package" in line and "NIXL_ERR_NOT_FOUND counts as" in line:
        return "startup_version" if "counts as sent nothing" in line else "startup_warning"
    if WARNING_FRAGMENT in line:
        return "startup_warning"
    if POST.search(line):
        return "failed_post"
    if STATE.search(line):
        return "failed_state"
    if NOT_FOUND.search(line):
        return "not_found"
    if "ATRIUM_NIC drain" in line:
        return "drain"
    if "NIXL WRITE to" in line:
        return "write_diagnostic"
    if "is uncertain (status bits" in line:
        return "uncertain"
    if "native poster:" in line or "native counter poster:" in line:
        return "native_poster_diagnostic"
    return None


def operation(line, kind):
    if kind in ("startup_warning","startup_version"):
        return "startup version check"
    explicit = re.search(r"(?:\bop=|\bNIXL |\bunquiet_)(READ|WRITE)\b", line, re.I)
    if explicit:
        return explicit[1].upper()
    if "counter" in line.lower() or "native poster: " in line.lower() or re.search(r"\bunquiet_(?:READ|data)_", line):
        return "READ"
    return "unspecified by source"


def event(run, path, lineno, line, kind, epoch, registered):
    rank = rank_of(path, line, registered)
    return {"source": f"{path.relative_to(run)}:{lineno}", "rank": rank, "operation": operation(line, kind),
            "kind": kind, "epoch": epoch, "utc": datetime.fromtimestamp(epoch, timezone.utc).isoformat() if epoch is not None else None,
            "not_found": bool(NOT_FOUND.search(line)), "text": line.strip()}


def summarize(events, registered, expected):
    # A rank logger may mirror its stdout to the separate rank file. Prefer the
    # rank-labelled worker log lines whenever they exist. Keep all source lines.
    counts = {}
    for name in sorted(registered):
        rows = [r for r in events if r["kind"] == "startup_warning" and r["rank"] == name]
        worker = [r for r in rows if ROLE.search(r["source"].rsplit(":", 1)[0])]
        counts[name] = len(worker or rows)
    warnings = [r for r in events if r["kind"] == "startup_warning"]
    unknown = [r for r in warnings if not r["rank"]]
    passed = len(registered) == 32 and expected is not None and all(n == expected for n in counts.values()) and not unknown and all(EXPECTED_WARNING in r["text"] for r in warnings)
    return {"counts_by_rank": counts, "warning_lines": len(warnings), "unattributed_warnings": unknown,
            "expected_warning_count_per_rank": expected, "warning_counts_pass": passed, "event_lines": dict(sorted(Counter(r["kind"] for r in events).items()))}
