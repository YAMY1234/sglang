"""Report per-shape timings and gate acceptance against same-run served A/A."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics as st

ERROR_KEYS = ("max_abs", "max_rel", "rel_l2", "max_token_rel_l2")
UNEXPOSED_FC1 = "backend does not expose packed intermediate"


def is_finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def finite_values(rows, key):
    return [r[key] for r in rows if is_finite(r.get(key))]


def span(rows, key, digits=1):
    values = finite_values(rows, key)
    return f"{min(values):.{digits}f}–{max(values):.{digits}f}" if values else "—"


def fc1_status(checks):
    if not checks:
        return "unmeasured", False
    for row in checks:
        packed = row.get("fc1_packed_bitwise")
        if packed is True:
            continue
        if "fc1_packed_bitwise" in row and packed is None and row.get("fc1_check") == UNEXPOSED_FC1:
            continue
        return "failed/missing", False
    exposed = sum(r.get("fc1_packed_bitwise") is True for r in checks)
    if exposed == len(checks):
        return "exact", True
    if exposed == 0:
        return "unexposed (explicit)", True
    return "inconsistent exposure", False


def errors_valid(checks):
    return bool(checks) and all(
        r.get("finite") is True and r.get("ref_finite") is True
        and all(is_finite(r.get(k)) and r[k] >= 0 for k in ERROR_KEYS)
        for r in checks
    )


def check_issues(checks, label):
    issues = []
    reps = {r.get("rep") for r in checks if isinstance(r.get("rep"), int)}
    if len(checks) < 3 or len(reps) < 3:
        issues.append(f"{label}: need >=3 checks across >=3 reps")
    if not errors_valid(checks):
        issues.append(f"{label}: nonfinite/missing output or error metric")
    _, fc1_ok = fc1_status(checks)
    if not fc1_ok:
        issues.append(f"{label}: FC1 failed/missing")
    return issues


def timing_issues(windows, arm):
    expected = 6 if arm == "served" else 3
    per_rep = Counter(r.get("rep") for r in windows)
    per = 2 if arm == "served" else 1
    issues = []
    if len(windows) != expected or per_rep != Counter({0: per, 1: per, 2: per}):
        issues.append(f"{arm}: need {expected} windows in reps 0,1,2")
    for row in windows:
        if any(not is_finite(row.get(k)) or row[k] <= 0 for k in ("unit_ms", "clock_mhz_median", "power_w_median")):
            issues.append(f"{arm}: invalid timing/clock/power")
            break
        if not is_finite(row.get("cap_share")) or not 0 <= row["cap_share"] <= 1:
            issues.append(f"{arm}: invalid/missing cap_share")
            break
    return issues


def timing_comparison(windows, controls):
    values = finite_values(windows, "unit_ms")
    base = finite_values(controls, "unit_ms")
    if not values or not base or min(base) <= 0:
        return "unmeasured", None, None
    delta = st.median(values) - st.median(base)
    overlap = min(values) <= max(base) and min(base) <= max(values)
    label = "tied" if overlap else ("faster" if delta < 0 else "slower")
    return label, delta, -100 * delta / st.median(base)


def analyze(path):
    print(f"\nSource: [{path.name}]({path.resolve()})\n")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    environments = [r for r in rows if r.get("part") == "env"]
    if len(environments) != 1:
        print(f"REJECTED: expected exactly one env record, found {len(environments)}; mixed or unidentified runs are not summarized.")
        return
    args = environments[0].get("args", {})
    mode = args.get("mode")
    if mode not in ("time", "smoke"):
        print(f"REJECTED: acceptance supports time/smoke files, got mode={mode!r}.")
        return
    tokens = [int(value) for value in str(args["tokens"]).split(",")]
    cases = str(args["cases"]).split(",")
    arms = list(dict.fromkeys(str(args.get("backends", "served")).split(",")))
    expected = {(t, case, arm) for t in tokens for case in cases for arm in arms}
    file_issues = []
    done = [r for r in rows if r.get("part") == "done"]
    if len(done) != 1 or done[0].get("mode") != mode:
        file_issues.append("file has no unique matching done record")
    if "served" not in arms:
        file_issues.append("served control is not declared")
    windows, checks = defaultdict(list), defaultdict(list)
    check_part = "post_smoke" if mode == "time" else "smoke"
    for row in rows:
        if row.get("part") not in ("window", check_part):
            continue
        key = (row.get("tokens"), row.get("case"), row.get("arm"))
        if key not in expected:
            file_issues.append(f"undeclared token/route/arm: {key}")
        (windows if row["part"] == "window" else checks)[key].append(row)
    if mode == "time":
        for t in tokens:
            for case in cases:
                wanted = arms + ["served"]
                for rep in range(3):
                    actual = [r["arm"] for r in rows if r.get("part") == "window" and (r.get("tokens"), r.get("case"), r.get("rep")) == (t, case, rep)]
                    ordered = wanted if rep % 2 == 0 else list(reversed(wanted))
                    if arms[0] != "served" or len(arms) < 2 or actual != ordered:
                        file_issues.append(f"T{t}/{case}/rep{rep}: missing or invalid A/B/A order")
    print(f"Mode: {mode}; counts are timing windows / {check_part} checks. Energy is median(P_regression × unit_ms / 1000); missing regression samples are reported explicitly.")
    print("\n| Tokens | Route | Arm | ms median [min,max] | MHz range | W range | min cap_share | J/call (samples) | windows/checks | max abs / max rel | rel L2 / max token rel L2 | FC1 | A/A envelope |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    decisions = []
    for t in tokens:
        for case in cases:
            controls = windows[(t, case, "served")]
            aa = checks[(t, case, "served")]
            aa_issues = check_issues(aa, "A/A")
            if mode == "time":
                aa_issues += timing_issues(controls, "served")
            for arm in arms:
                ws, cs = windows[(t, case, arm)], checks[(t, case, arm)]
                issues = list(file_issues) + aa_issues + check_issues(cs, arm)
                if mode == "time":
                    issues += timing_issues(ws, arm)
                envelope = "unmeasured"
                if errors_valid(cs) and errors_valid(aa):
                    envelope = "within" if all(max(r[k] for r in cs) <= max(r[k] for r in aa) for k in ERROR_KEYS) else "outside"
                elif cs and aa:
                    envelope = "invalid metrics"
                if envelope != "within":
                    issues.append(f"output error envelope {envelope}")
                ms = finite_values(ws, "unit_ms")
                timing = f"{st.median(ms):.5f} [{min(ms):.5f},{max(ms):.5f}]" if ms else "—"
                cap = finite_values(ws, "cap_share")
                cap_text = f"{min(cap):.4f}" if cap else "—"
                energy = [r["power_w_regression"] * r["unit_ms"] / 1000 for r in ws if is_finite(r.get("power_w_regression")) and r["power_w_regression"] > 0 and is_finite(r.get("unit_ms"))]
                energy_text = f"{st.median(energy):.4f} ({len(energy)}/{len(ws)})" if energy else "—"
                maxima = [max(finite_values(cs, k), default=None) for k in ERROR_KEYS]
                metric_text = [f"{v:.6g}" if v is not None else "—" for v in maxima]
                fc1, _ = fc1_status(cs)
                print(f"| {t} | {case} | {arm} | {timing} | {span(ws, 'clock_mhz_median')} | {span(ws, 'power_w_median')} | {cap_text} | {energy_text} | {len(ws)}/{len(cs)} | {' / '.join(metric_text[:2])} | {' / '.join(metric_text[2:])} | {fc1} | {envelope} |")
                if arm != "served":
                    label, delta, reduction = timing_comparison(ws, controls)
                    if issues:
                        final = "REJECTED: " + "; ".join(dict.fromkeys(issues))
                    elif mode == "smoke":
                        final = "numerics pass; timing unmeasured"
                    elif label == "faster":
                        final = "ACCEPTED SPEEDUP"
                    else:
                        final = "valid comparison; no speedup"
                    decisions.append((t, case, arm, label, delta, reduction, final))
    print("\n| Tokens | Route | Candidate | Δ layer ms | Δ PP1 ms (12 calls, estimate) | time reduction | timing status | final acceptance |")
    print("|---|---|---|---:|---:|---:|---|---|")
    for t, case, arm, label, delta, reduction, final in decisions:
        d = f"{delta:+.5f}" if delta is not None else "—"
        pp = f"{12 * delta:+.5f}" if delta is not None else "—"
        pct = f"{reduction:+.2f}%" if reduction is not None else "—"
        print(f"| {t} | {case} | {arm} | {d} | {pp} | {pct} | {label} | {final} |")
    print()
    for arm in (a for a in arms if a != "served"):
        verdicts = [r[-1] for r in decisions if r[2] == arm]
        if any(v.startswith("REJECTED") for v in verdicts):
            overall = "REJECTED: at least one declared token/route cell failed acceptance."
        elif verdicts and all(v == "ACCEPTED SPEEDUP" for v in verdicts):
            overall = "ACCEPTED SPEEDUP in every declared token/route cell."
        else:
            overall = "No accepted speedup across every declared token/route cell."
        print(f"{arm}: {overall}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    for filename in args.files:
        try:
            analyze(Path(filename))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            print(f"REJECTED: cannot validate {filename}: {exc}")


if __name__ == "__main__":
    main()
