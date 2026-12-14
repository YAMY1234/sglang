#!/usr/bin/env python3
"""Read the second native client's export and compare equal-duration completion cohorts."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client_analysis"))
import score as base
from compare import fmt, starved


def window_rows(tree, lo, hi):
    return [r for r in tree["turns"] if lo * base.NS <= r[2] < hi * base.NS]


def cohort(trees, lo, hi):
    return base.measure([r for tree in trees.values() for r in window_rows(tree, lo, hi)], hi - lo)


def score_w2(args):
    raw = base.artifact(args.logs, "profile_export.jsonl")
    phase_path = base.artifact(args.logs, "profile_export_aiperf.json")
    ap = base.get_json(phase_path)
    config = ap["input_config"]
    phase, = config["phases"]
    duration = int(phase["duration"])
    if not 0 < duration <= 1500 or duration != phase["duration"]:
        raise ValueError("Invalid W2 phase duration " + str(phase["duration"]))
    aggregates = sorted(args.logs.glob("agentx_c*.json"))
    if len(aggregates) != 1:
        raise ValueError(f"Expected one native AgentX aggregate under {args.logs}, found {aggregates}")
    native = base.get_json(aggregates[0])
    rate = native["request_metrics"]["throughput"]
    counts, errors, trees, first_send, last_end = base.group_rows(base.raw_rows(raw))
    t0 = base.exact_t0(ap["start_time"], first_send)
    for tree in trees.values():
        first = tree["first"]
        if first and not t0 <= first[0] < t0 + duration * base.NS:
            tree["first"] = None
    ledger, duplicates = base.make_ledger(trees, t0)
    all_rows = [r for tree in ledger.values() for r in tree["turns"]]
    span = (last_end - first_send) / base.NS
    native_metrics = base.measure(all_rows, span)
    bench = base.phase_receipt(args.benchmark or args.logs/"benchmark.out")
    firsts = [t["first"] for t in ledger.values() if t["first"]]
    stats = bench["stats"]
    warm = stats.get("warmup_complete", {})
    acct = native["request_accounting"]
    prof = stats.get("profiling_complete", {})
    checks = {
        "duration_as_launched": (args.duration is None or args.duration == duration) and
            stats.get("profiling_started", {}).get("target") == duration,
        "profiling_concurrency": phase.get("concurrency") == 1100 and native["conc"] == 1100,
        "native_shape": native["num_gpus"] == 32 and native["num_prefill_gpu"] == native["num_decode_gpu"] == 16,
        "native_scenario": config.get("scenario") == "inferencex-agentx-mvp" and not config.get("unsafe_override") and
            ap.get("metadata", {}).get("submission_valid") is True,
        "client_policy": phase.get("timing_mode") == "agentic_replay" and phase.get("warmup_requests_per_lane") == 10 and
            [ds.get("random_seed") for ds in config["datasets"]] == [42],
        "full_native_warmup": warm.get("completed") == stats.get("warmup_started", {}).get("target")
            == counts.get("warmup") == acct.get("records_warmup_dropped") and warm.get("errors") == warm.get("cancelled") == 0,
        "native_completed": prof.get("completed") == len(all_rows) == native["num_requests_successful"],
        "native_record_count": acct["records_total"] == counts["profiling"] + counts["warmup"],
        "native_span": abs(span - rate["duration_seconds"]) < .00002,
        "native_y": abs(native_metrics["total_tok_s_gpu"] - rate["per_gpu"]["total_tput_tps"]) < .0001,
        "native_ttft": abs(native_metrics["ttft_p90_s"] - native["request_metrics"]["latency"]["ttft"]["p90"]) < .00002,
    }
    basis = dict(official=native_metrics, configured=base.measure(all_rows, duration), full=cohort(ledger, 0, duration))
    if duration >= 900:
        basis["last900"] = cohort(ledger, duration-900, duration)
    result = dict(duration_s=duration, launched_duration_s=args.duration, t0_ns=t0,
            t0_utc=datetime.fromtimestamp(t0 / base.NS, timezone.utc).isoformat(),
            first_start_ns=first_send, last_end_ns=last_end, checks=checks, bases=basis, benchmark=bench,
            paths={str(p):base.file_hash(p) for p in (raw, phase_path, aggregates[0])},
            aiperf_source=str(phase_path), native_source=str(aggregates[0]), input_source=str(raw),
            phase=phase, datasets=config["datasets"], submission=ap.get("metadata", {}),
            native_accounting=acct, native_throughput=rate, exported_records=dict(counts), exported_errors=dict(errors),
            first_timed_turn=dict(total=len(firsts), known_hit=sum(f[2] is not None for f in firsts),
                zero_hit=sum(f[2] == 0 for f in firsts), with_warmup_but_no_first=sum(t["warm"] > 0 and t["first"] is None for t in ledger.values())),
            physical_roots=len(ledger), duplicate_group_sizes=duplicates)
    args.output.mkdir(exist_ok=True, parents=True)
    base.write_json(args.output/"c1100.json", result)
    base.write_json(args.output/"c1100-turns.json.gz", ledger)
    print(json.dumps(dict(w2_duration=duration, t0=result["t0_utc"], checks=checks, official=native_metrics)))
    return 0 if all(checks.values()) else 2


def session_views(arms, lo, hi, dest):
    names = list(arms)
    trees = {n:a["ledger"] for n,a in arms.items()}
    ids = sorted(set().union(*(t.keys() for t in trees.values())))
    groups = {n:{sid:window_rows(t,lo,hi) for sid,t in group.items()} for n,group in trees.items()}
    peak = {sid:max((r[3] for n in arms for r in groups[n].get(sid, [])), default=0) for sid in ids}
    longest = min(peak, key=lambda s:(-peak[s],s))
    views = {n:dict(all=[],without_longest=[],paired=[]) for n in arms}
    flagged = {n:0 for n in arms}
    absent = {n:0 for n in arms}
    with dest.open("w") as stream:
        w = csv.writer(stream, delimiter="\t", lineterminator="\n")
        w.writerow(["logical_session","starved_in","paired_turns"] + [f"{n}/{key}" for n in names for key in
            ("physical_root","warmup_turns","completed","first_timed_prompt","first_timed_cached","min_prompt","max_prompt")])
        for sid in ids:
            rr = [groups[n].get(sid, []) for n in names]
            counts = list(map(len,rr))
            flag = next((n for i,n in enumerate(names) if starved(counts[i],counts[1-i])), None)
            details = []
            for i,n in enumerate(names):
                t = trees[n].get(sid)
                first = t and t["first"]
                details += [t["root"] if t else None, t["warm"] if t else None, counts[i], first[1] if first else None,
                            first[2] if first else None, min((r[3] for r in rr[i]),default=None), max((r[3] for r in rr[i]),default=None)]
                views[n]["all"].extend(rr[i])
                if sid != longest:
                    views[n]["without_longest"].extend(rr[i])
            paired = 0
            if flag:
                flagged[flag] += 1
                absent[flag] += sid not in trees[flag]
            else:
                maps = [{(r[0],r[1]):r for r in rows} for rows in rr]
                common = sorted(maps[0].keys() & maps[1].keys())
                paired = len(common)
                for i,n in enumerate(names):
                    views[n]["paired"].extend(maps[i][key] for key in common)
            w.writerow([sid,flag,paired,*details])
    return dict(lo_s=lo,hi_s=hi,views={n:{key:base.measure(rows,hi-lo) for key,rows in v.items()} for n,v in views.items()},
                longest=longest,longest_prompt=peak[longest],starved=flagged,absent_among_starved=absent, session_counts=str(dest))


def metric_cell(row):
    if row is None:
        return "unavailable"
    return " / ".join([fmt(row["total_tok_s_gpu"],2), fmt(row["ttft_p50_s"],3), fmt(row["ttft_p90_s"],3),
                      fmt(row["token_hit_pct"],3), fmt(row["completions"],0)])


def compare_w2(args):
    w1, w2 = [base.get_json(path) for path in (args.w1,args.w2)]
    s1, s2 = (base.get_json(path.with_name(path.stem+"-turns.json.gz")) for path in (args.w1,args.w2))
    dur = w2["duration_s"]
    d1 = int(w1["phase"][0]["duration"])
    arms = dict(c1024=dict(ledger=s1,summary=w1), c1100=dict(ledger=s2,summary=w2))
    args.output.mkdir(exist_ok=True, parents=True)
    views = {"full":session_views(arms,0,dur,args.output/"w2-session-counts.tsv")}
    if dur >= 900:
        views["last900"] = session_views(arms,dur-900,dur,args.output/"w2-last900-session-counts.tsv")
    fixed = []
    fixed += [("Native successful span, including drain", w1["official"], w2["bases"]["official"]),
              ("All successes / own configured duration", w1["configured_3600"],w2["bases"]["configured"]),
              ("Exact full phase at own duration", w1["exact_hour"], w2["bases"]["full"]),
              (f"Matched [0, {dur:,}) s", views["full"]["views"]["c1024"]["all"],views["full"]["views"]["c1100"]["all"])]
    if dur >= 900:
        tail = views["last900"]["views"]
        fixed += [(f"Matched [{dur-900:,}, {dur:,}) s",tail["c1024"]["all"],tail["c1100"]["all"]),
                  ("Last 900 s of each phase",cohort(s1,d1-900,d1), w2["bases"]["last900"])]
    for key,view in views.items():
        if view["views"]["c1100"]["all"] != w2["bases"][key]:
            raise ValueError("c1100 recomputation differs for "+key)
    p1,p2 = dict(w1["phase"][0]), dict(w2["phase"])
    for key in ("concurrency","duration"):
        p1.pop(key,None);p2.pop(key,None)
    diffs = {k:[p1.get(k),p2.get(k)] for k in sorted(p1.keys()|p2.keys()) if p1.get(k)!=p2.get(k)}
    w1_ap = Path(w1["aiperf_source"])
    dataset_match = None
    if w1_ap.is_file():
        dataset_match = base.get_json(w1_ap)["input_config"]["datasets"] == w2["datasets"]
    detail = dict(w1_duration=d1,w2_duration=dur,w1_scorer_checks=w1["checks"],w2_scorer_checks=w2["checks"],
                  other_phase_differences=diffs,full_dataset_configuration_match=dataset_match,
                  metrics={label:dict(c1024=a,c1100=b) for label,a,b in fixed}, sessions=views,
                  first_timed_turns=dict(c1024=w1["first_timed_turn"],c1100=w2["first_timed_turn"]))
    base.write_json(args.output/"w2-comparison.json",detail)
    lines = ["### c1100 on the same boot", "",
        f"The c1024 send window lasted {d1:,} s and the subsequent c1100 send window lasted {dur:,} s. "
        "Every fixed-window rate credits successful requests whose completion lies inside the specified half-open interval. "
        "Times are relative to each client's native profiling T0.", "",
        "| Cohort | c1024 | c1100 | Throughput change |","| --- | --- | --- | ---: |"]
    for label,row1,row2 in fixed:
        delta=row2["total_tok_s_gpu"]/row1["total_tok_s_gpu"]-1 if row1["total_tok_s_gpu"] else None
        lines.append(f"| {label} | {metric_cell(row1)} | {metric_cell(row2)} | "+(f"{delta:+.2%}" if delta is not None else "unavailable")+" |")
    lines += ["", "Cells give tok/s/GPU, TTFT p50/p90 in seconds, token-weighted cache hit (%) and completed requests. "
         f"Successful spans were {w1['official']['span_s']:,.3f} and {w2['bases']['official']['span_s']:,.3f} s respectively.", "",
         "| Exact W2-relative cohort | Session view | c1024 | c1100 |","| --- | --- | --- | --- |"]
    for group,view in views.items():
        for key,label in (("all","All"),("without_longest","Without longest"),("paired","Matched turns after either-arm starvation exclusion")):
            vv = view["views"]
            lines.append(f"| [{view['lo_s']:,}, {view['hi_s']:,}) s | {label} | {metric_cell(vv['c1024'][key])} | {metric_cell(vv['c1100'][key])} |")
        lines.append("")
    lines += ["A low-completion tree has zero completed turns against a nonzero peer, or at most one quarter of the peer's count with a four-turn minimum deficit. "
              "Matching uses source trace, warm-up child-stream/turn signature, and first-send ordinal for identical copies. "
              "The TSV files include unmatched trees, first timed prompt and cached tokens, and each arm's completed prompt-size range.", ""]
    for key,view in views.items():
        lines.append(f"- [{view['lo_s']:,}, {view['hi_s']:,}) s had {view['starved']['c1024']:,}/{view['starved']['c1100']:,} "
            f"one-sided low-completion trees in c1024/c1100, including {view['absent_among_starved']['c1024']:,}/{view['absent_among_starved']['c1100']:,} absent matching trees. "
            f"Longest prompt was {view['longest_prompt']:,} tokens in `{view['longest']}`.")
    lines.append("")
    for name,doc in (("c1024",w1),("c1100",w2)):
        log=doc["benchmark"]["stats"]
        done=log.get("profiling_complete",{})
        first=doc["first_timed_turn"]
        lines.append(f"- {name} completed {log['warmup_complete']['completed']:,} warm-up requests. The timed runner sent {log['profiling_sending_complete']['sent']:,}, "
                     f"completed {done['completed']:,}, cancelled {done['cancelled']:,} and reported {done['errors']:,} errors. "
                     f"The first timed turn had zero cached tokens on {first['zero_hit']:,}/{first['known_hit']:,} observed trees with known hit.")
    (args.output/"w2-client-report.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(dict(w2_duration=dur,rows=len(fixed),windows=list(views),other_phase_differences=diffs,dataset_match=dataset_match)))
    return 0 if not diffs and dataset_match is not False else 2


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmds=parser.add_subparsers(dest="cmd",required=True)
    score=cmds.add_parser("score")
    score.add_argument("--logs",type=Path,required=True)
    score.add_argument("--benchmark",type=Path)
    score.add_argument("--duration",type=int,help="Selected send duration to verify against the client")
    score.add_argument("--output",type=Path,required=True)
    compare=cmds.add_parser("compare")
    compare.add_argument("--w1",type=Path,required=True,help="Prior score.py c1024.json")
    compare.add_argument("--w2",type=Path,required=True,help="This script's c1100.json")
    compare.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    raise SystemExit((score_w2 if args.cmd=="score" else compare_w2)(args))
