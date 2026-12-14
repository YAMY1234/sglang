#!/usr/bin/env python3
"""Score the PP and decode engine logs from an S21R render on a login CPU."""
import argparse
from collections import Counter, defaultdict
import csv
import datetime as dt
import gzip
import json
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode_extract
from transport import transport_kind

SAMPLE = re.compile(r"stacks-pp0-(\d+)\.txt")
QUEUE = re.compile(r"#queue-req:\s*(\d+)")
WORKER = re.compile(r"_prefill_w(\d+)")
EFLAGS = re.compile(r"\b(nic_errors|nic_peer_drops|n_xfer_err|nic_failed|load_errors|demote_errors|probe_failures|connect_errors)=(\d+)")
NATIVE_COUNTS = ("nic_errors", "nic_peer_drops", "n_xfer_err")
OLD_MOVER_COUNTS = ("load_errors", "demote_errors", "probe_failures", "connect_errors")
LOCAL_PST = -8
DECODE_CADENCE = 40  # 00b82276f067, arg_groups/fields/observability.py:136-139


def paths(directory, pattern):
    matches = sorted(directory.glob(pattern)) + sorted(directory.glob(pattern + ".gz"))
    return [path for path in matches if path.suffix != ".gz" or not path.with_suffix("").is_file()]


def stream(path):
    return (gzip.open if path.suffix == ".gz" else open)(path, "rt", errors="replace")


def avg(samples):
    return statistics.mean(samples) if samples else None


def ratio(n, d):
    return n / d if d else None


def pct(n, d):
    return ratio(100 * n, d)


def p90(xs):
    if not xs:
        return None
    ordered = sorted(xs)
    index = (len(xs)-1)*.9
    return ordered[int(index)] + (index%1)*(ordered[min(int(index)+1,len(xs)-1)]-ordered[int(index)])


def pressure(rows, lo, hi):
    inside = [row for row in rows if lo <= row["t"] < hi]
    if not inside:
        return None
    out = decode_extract.window_summary(rows, [], lo, hi)
    state = out["state_time_weighted_est"]
    minute = defaultdict(list)
    for row in inside:
        if "MU" in row:
            minute[int((row["t"]-lo)//60)].append(row["MU"])
    bins = [avg(v) for i, v in sorted(minute.items()) if lo + (i+1)*60 <= hi]
    return {
        "samples": len(inside), "first_line": inside[0]["line"], "last_line": inside[-1]["line"],
        "coverage_s": out["state_coverage_s"], "mamba_slot_full_wall_pct": 100*state["MU"]["fraction_ge_0995"] if "MU" in state else None,
        "full_dp_minutes": sum(float(f"{m:.2f}") >= .99 for m in bins), "sampled_dp_minutes": len(bins),
        "max_running": max(row["R"] for row in inside), "mean_running_time_weighted": state.get("R",{}).get("mean"),
        "wall_ms_per_decode_step": ratio(1000*(inside[-1]["t"] - inside[0]["t"]), (len(inside)-1)*DECODE_CADENCE),
        "r_times_al_over_tps_step_ms_est": state.get("step_ms_est",{}).get("mean"),
        "accept_len_weighted": out["accept_length_token_weighted_est"],
    }


def fwd_data(path):
    records = []
    with stream(path) as f:
        for row in csv.DictReader(f):
            if None in row.values():
                continue
            t, busy, cpu, dep = (float(row[k]) for k in ("wall_s", "fwd_ms", "gap_cpu_ms", "gap_dep_ms"))
            if min(busy,cpu,dep) >= 0:
                records.append((t,busy,int(row["queue_len"])))
    return records


def window_queue(rows,lo,hi):
    inside = [q for t,q in rows if lo <= t < hi]
    wall = nonempty = area = 0.
    for (t,q),(u,_) in zip(rows,rows[1:]):
        overlap=max(0.,min(u,hi)-max(t,lo))
        if 0 < u-t <= 10 and overlap:
            wall+=overlap
            nonempty+=overlap*(q>0)
            area+=overlap*q
    return dict(forwards=len(inside), batch_mean=avg(inside), batch_p90=p90(inside),
                wall_mean_est=ratio(area,wall), wall_nonempty_pct_est=pct(nonempty,wall), coverage_s=wall)


def pp_source(path):
    worker=int(WORKER.search(path.name)[1])
    queues = []
    diags = []
    stage_pid = None
    with stream(path) as f:
        for line in f:
            if "PP stack sampler on" in line and (m:=SAMPLE.search(line)):
                stage_pid = int(m[1])
            elif "PP0]" in line and "Prefill batch" in line and (m:=QUEUE.search(line)):
                stamp=decode_extract.timestamp(line,LOCAL_PST)
                if stamp is not None:
                    queues.append((stamp,int(m[1])))
            elif "PP bubble diag: " in line:
                try:
                    j=json.loads(line.split("PP bubble diag: ",1)[1])
                except json.JSONDecodeError:
                    continue
                stamp=decode_extract.timestamp(line,LOCAL_PST)
                if j["pp_rank"] == 0 and stamp is not None:
                    diags.append((stamp,j["queue_sum"],j["queued_passes"],j["passes"]))
    return worker,stage_pid,queues,diags


def errors(files):
    ranks, counts, examples = {}, Counter(), {}
    for path in files:
        with stream(path) as f:
            for lineno,line in enumerate(f,1):
                if "[ATRIUM_SGL]" in line and " stats " in line and " mover " in line:
                    rank=re.search(r"\[ATRIUM_SGL\]\s+(\S+)\s+stats\b",line)
                    if rank:
                        vals={k:int(v) for k,v in EFLAGS.findall(line.split(" mover ",1)[1])}
                        old=ranks.setdefault(rank[1], {"samples":0,"max":{},"last_source":None})
                        old["samples"] += 1
                        old["last_source"]=f"{path}:{lineno}"
                        for k in set(OLD_MOVER_COUNTS).union(vals):
                            old["max"][k]=max(old["max"].get(k,0), vals.get(k,0))
                if any(s in line.lower() for s in ("fail", "uncertain", "check_xfer_state","transfer_ended_err",
                                                    "counter_poll_exception", "nixl write to", "disk quota exceeded")):
                    fault=transport_kind(line)
                    if fault == "write_diagnostic" and re.search(r"NIXL WRITE to \S+: ERR\b",line):
                        fault="failed_state"
                    if "Disk quota exceeded" in line:
                        fault="edquot"
                    if fault in ("failed_post","failed_state","edquot"):
                        counts[fault]+=1
                        if len(examples.setdefault(fault,[])) < 3:
                            examples[fault].append({"source":f"{path}:{lineno}","line":line.strip()[-650:]})
    return {"scope":"Boot through end of available logs; a worker can mirror a rank line.",
            "sources":[str(p) for p in files],"ranks_with_mover_stats":len(ranks),"rank_counters":ranks,
            "line_counts":{k:counts[k] for k in ("failed_post","failed_state","edquot")},"examples":examples,
            "native_split_counters":{k:max((r["max"][k] for r in ranks.values() if k in r["max"]),default=None) for k in NATIVE_COUNTS},
            "hit_accuracy_label":"pre-drain fix, not checkable"}


def extract(logs,t0,seconds):
    d_files=paths(logs,"*_decode_w*.out")
    p_files=paths(logs,"*_prefill_w*.out")
    dstreams,_,_,sources=decode_extract.load(d_files,t0,LOCAL_PST)
    windows=[(a,min(a+600,seconds)) for a in range(0,seconds,600)]
    if (0,seconds) not in windows:
        windows.append((0,seconds))
    results={f"{a}-{b}":{"decode":{},"prefill":{},"forwards":{}} for a,b in windows}
    selected={}
    for k,s in sorted(dstreams.items()):
        if any(0 <= r["t"] < seconds for r in s) and k[0] not in selected:
            selected[k[0]]=k
    for dp,k in sorted(selected.items()):
        rows=dstreams[k]
        for a,b in windows:
            z=pressure(rows,a,b)
            if z:
                z.update(source=k[3],tp=k[1]);results[f"{a}-{b}"]["decode"][dp]=z
    pids={}
    for path in p_files:
        worker,pid,queue,diags=pp_source(path)
        if pid is not None:
            pids[pid]=worker
        for a,b in windows:
            q=window_queue(queue,t0+a,t0+b)
            snapshots=[r for r in diags if t0+a <= r[0] < t0+b]
            if q["forwards"] or snapshots:
                n=sum(r[3] for r in snapshots)
                q.update(source=str(path),scheduler_passes=n,requests_per_pass=ratio(sum(r[1] for r in snapshots),n),
                         nonempty_pass_pct=pct(sum(r[2] for r in snapshots),n),diagnostic_intervals=len(snapshots))
                results[f"{a}-{b}"]["prefill"][worker]=q
    for path in sorted((logs/"ppdiag").rglob("fwd-pp[01]-*.csv*")):
        m=re.fullmatch(r"fwd-pp([01])-(\d+)\.csv(?:\.gz)?",path.name)
        if not m or (path.suffix == ".gz" and path.with_suffix("").exists()):
            continue
        pp,pid=map(int,m.groups())
        rows=fwd_data(path)
        for a,b in windows:
            inside=[row for row in rows if t0+a <= row[0] < t0+b]
            if inside:
                q=[r[2] for r in inside]
                results[f"{a}-{b}"]["forwards"][f"pp{pp}-{pid}"]={
                    "source":str(path),"pp":pp,"worker":pids.get(pid) if pp==0 else None,"pid":pid,
                    "n":len(q),"queue_mean":avg(q),"queue_p90":p90(q),"nonempty_forward_pct":pct(sum(v>0 for v in q),len(q)),
                    "duty_pct":sum(r[1] for r in inside)/(10*(b-a))}
    rank_files=paths(logs/"atrium","rank-*.log")
    return dict(logs=str(logs),t0=t0,seconds=seconds,decode_log_interval=DECODE_CADENCE,
                decode_sources=sources,windows=results,
                transport=errors(p_files+d_files+rank_files))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs",type=Path);p.add_argument("t0",help="exact profiling start, Unix epoch or UTC ISO text")
    p.add_argument("--seconds",type=int,default=3600)
    args=p.parse_args()
    try:
        start=float(args.t0)
    except ValueError:
        start=dt.datetime.fromisoformat(args.t0.replace("Z","+00:00")).timestamp()
    json.dump(extract(args.logs.resolve(),start,args.seconds),sys.stdout,separators=(",",":"),allow_nan=False)
    print()
