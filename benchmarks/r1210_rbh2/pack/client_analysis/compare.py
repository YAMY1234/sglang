#!/usr/bin/env python3
"""Compare two exact one-hour completion windows, with a per-session starvation ledger."""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import DURATION, NS, get_json, measure, write_json


def starved(count, peer):
    return peer > 0 and (count == 0 or (count * 4 <= peer and peer - count >= 4))


def by_turn(rows):
    return {(r[0], r[1]): r for r in rows}


def comparison(arms, destination):
    names = list(arms)
    assert len(arms) == 2
    groups = {name:{key:[r for r in tree["turns"] if 0 <= r[2] < DURATION * NS]
                    for key,tree in data["trees"].items()} for name,data in arms.items()}
    all_sessions = sorted(set().union(*[set(group) for group in groups.values()]))
    peaks = {key:max((r[3] for group in groups.values() for r in group.get(key, ())), default=0) for key in all_sessions}
    longest = min(peaks, key=lambda k:(-peaks[k], k))
    views = {name:dict(all=[], without_longest=[], paired_without_starved=[]) for name in names}
    starved_count = {name:0 for name in names}
    absent_count = {name:0 for name in names}
    destination.mkdir(parents=True, exist_ok=True)
    ledger = destination/"session-counts.tsv"
    starved_ledger = destination/"starved-sessions.tsv"
    fields = ["session","starved_in","paired_turns"]
    for name in names:
        fields += [f"{name}/{key}" for key in ("root","warmup_turns","completions","first_prompt","first_cached","min_prompt","max_prompt")]
    with ledger.open("w") as complete, starved_ledger.open("w") as flagged:
        writers = [csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n") for f in (complete,flagged)]
        for w in writers:
            w.writeheader()
        for sid in all_sessions:
            entry = dict(session=sid, starved_in="", paired_turns=0)
            rows = [groups[n].get(sid,[]) for n in names]
            counts = [len(r) for r in rows]
            flag = None
            for i,name in enumerate(names):
                tree = arms[name]["trees"].get(sid)
                r = rows[i]
                first = tree and tree.get("first")
                if starved(counts[i], counts[1-i]):
                    flag = name
                    entry["starved_in"] = name
                    starved_count[name] += 1
                    absent_count[name] += tree is None
                entry.update({f"{name}/root": tree["root"] if tree else "",
                    f"{name}/warmup_turns": tree["warm"] if tree else "",
                    f"{name}/completions": counts[i], f"{name}/first_prompt": first[1] if first else "",
                    f"{name}/first_cached": first[2] if first else "",
                    f"{name}/min_prompt": min((v[3] for v in r),default=""),
                    f"{name}/max_prompt": max((v[3] for v in r),default="")})
                views[name]["all"].extend(r)
                if sid != longest:
                    views[name]["without_longest"].extend(r)
            if flag is None:
                maps = [by_turn(r) for r in rows]
                keys = sorted(maps[0].keys() & maps[1].keys())
                entry["paired_turns"] = len(keys)
                for i,name in enumerate(names):
                    views[name]["paired_without_starved"].extend(maps[i][key] for key in keys)
            writers[0].writerow(entry)
            if flag is not None:
                writers[1].writerow(entry)
    views = {name:{key:measure(rows,DURATION) for key,rows in vv.items()} for name,vv in views.items()}
    return dict(views=views, longest=longest, longest_prompt=peaks[longest], roots_union=len(all_sessions),
                starved=starved_count, absent_among_starved=absent_count,
                first_turn={n:a["summary"]["first_timed_turn"] for n,a in arms.items()},
                session_table=ledger.name, starved_table=starved_ledger.name)


def fmt(number, decimals):
    return "unavailable" if number is None else f"{number:,.{decimals}f}"


def report(arms, pair, destination):
    names = list(arms)
    baseline, candidate = names
    summaries = {name:a["summary"] for name,a in arms.items()}
    lines = ["### Client throughput", "",
        "| Token accounting | " + " | ".join(names) + " | Change |",
        "| --- | ---: | ---: | ---: |"]
    for key, label in (("official","Official client span"),("configured_3600","All completions / 3,600 s"),
                       ("exact_hour","Completions in [T0, T0 + 3,600 s)")):
        scores = [summaries[n][key]["total_tok_s_gpu"] for n in names]
        span = [summaries[n][key]["span_s"] for n in names]
        y = [fmt(s,2) + (f" ({d:,.3f} s)" if key == "official" else "") for s,d in zip(scores,span)]
        lines.append(f"| {label} | "+ " | ".join(y) + f" | {(scores[1]/scores[0]-1)*100:+.3f}% |")
    lines += ["", "| Window or cohort | " + " | ".join(names) + " |","| --- | --- | --- |"]
    def cell(m):
        return f"{m['total_tok_s_gpu']:,.2f} / " + " / ".join(fmt(m[k],3) for k in ("ttft_p50_s","ttft_p90_s","ttft_p99_s","token_hit_pct"))
    for title,key in [("All successful profiling requests","official"),("Exact completion hour","exact_hour")]:
        lines.append(f"| {title} | " + " | ".join(cell(summaries[n][key]) for n in names) + " |")
    for idx in range(6):
        lines.append(f"| {600*idx:,}–{600*(idx+1):,} s | " + " | ".join(cell(summaries[n]["windows"][idx]) for n in names) + " |")
    lines += ["", "Cells show tok/s/GPU, TTFT p50/p90/p99 in seconds and input-token hit in percent. Each 600 s bin credits complete successful requests by end time. The denominator uses 32 serving GPUs.", "",
              "### Errors and completions", "", "| Metric | "+" | ".join(names)+" |","| --- | ---: | ---: |"]
    for kind, key in (("Warm-up completed","warmup_complete/completed"),("Warm-up errors","warmup_complete/errors"),
            ("Profiling sent","profiling_sending_complete/sent"),("Profiling completed after drain","profiling_complete/completed"),
            ("Profiling cancelled by runner","profiling_complete/cancelled"),("Profiling errors","profiling_complete/errors")):
        phase, field = key.split("/")
        lines += ["| "+kind+" | "+" | ".join(fmt(summaries[n]["benchmark"]["stats"][phase].get(field),0) for n in names)+" |"]
    lines += ["| Completed by T0 + 3,600 s | "+" | ".join(fmt(summaries[n]["exact_hour"]["completions"],0) for n in names)+" |","",
              "### Session sensitivity", "",
              "| Exact completion-hour cohort | " + " | ".join(names) + " |", "| --- | --- | --- |"]
    for label,key in (("All","all"),("Without longest","without_longest"),("Common turns, excluding either-arm starvation","paired_without_starved")):
        lines.append("| "+label+" | "+" | ".join(f"{pair['views'][n][key]['completions']:,} / "+cell(pair["views"][n][key]) for n in names)+" |")
    lines += ["", "The session table adds completed turns before tok/s/GPU, TTFT p50/p90/p99 and token hit. "
              f"The longest completed prompt had {pair['longest_prompt']:,} tokens in `{pair['longest']}`.", ""]
    for name in names:
        zero = pair["first_turn"][name]
        lines.append(f"- {name} had {pair['starved'][name]:,} one-sided low-completion session IDs, including "
            f"{pair['absent_among_starved'][name]:,} with no matching tree in its export. The first timed turn "
            f"had zero cached tokens in {zero['zero_hit']:,} of {zero['known_hit']:,} trees with known first-turn hit "
            f"({zero['total']:,} observed). Another {zero['with_warmup_but_no_first']:,} warmed trees had no first timed turn.")
    lines += ["", "A one-sided low-completion tree has zero turns against a nonzero peer, or at most one quarter of its peer's turns with a deficit of at least four. "
              "Trees are matched by source trace and warm-up child-stream/turn signature. Repeated copies with that signature are ordered by first request send, the timing field available in both exports. "
              "Cooling, different trajectory selection at different concurrency, and end-of-hour censoring can each affect counts. Pairing uses the common child-stream and turn index. "
              "All three session views retain 3,600 s and 32 GPUs in the denominator.",
              "", "The companion files `session-counts.tsv` and `starved-sessions.tsv` give every root ID, first prompt, and minimum/maximum completed prompt size by arm.", ""]
    (destination/"client-report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path, help="Scorer's S21R.json")
    parser.add_argument("--candidate", required=True, type=Path, help="Scorer's c1024.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [args.baseline,args.candidate]
    arms = {f.stem:dict(summary=get_json(f), trees=get_json(f.with_name(f.stem+"-turns.json.gz"))) for f in cases}
    if len(arms) != 2:
        raise ValueError("The two input names must distinguish the arms")
    pair = comparison(arms, args.output)
    for name,r in arms.items():
        if pair["views"][name]["all"] != r["summary"]["exact_hour"]:
            raise ValueError("Exact completion-hour pairing differs from unpaired input for " + name)
    write_json(args.output/"client-comparison.json", pair)
    report(arms, pair, args.output)
