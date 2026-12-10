#!/usr/bin/env python3
"""H8/9-node validity adapter using unchanged i2_read3 numerical routines.

I2's indexer REF0/null-format and eight-rank ENGAGED checks do not describe H8.
This adapter replaces only those checks with H8 actual-route counters on both
eight-rank prefill groups; it never pretends a REF0 indexer run was collected.
Two OFF collections set the floor and two ON collections set PRIMARY/SECOND.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from n9_common import accuracy_evidence, engine_records

spec = importlib.util.spec_from_file_location("i2_reader", HERE / "i2_read3.py")
i2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(i2)


def read(out, logs, flips):
    statuses={b:json.loads((out/('status-'+b+'.json')).read_text()) for b in ('A1','B1')}
    counters={b:json.loads((out/('engine-'+b+'.json')).read_text()) for b in statuses}
    sys.path.insert(0,str(HERE.parent))
    from m1_window_read import proof
    m1={b:json.loads((out/('m1-'+b+'.json')).read_text()) for b in statuses}
    summary = {"schema": "n9-accuracy-read/1", "label": "Rubin Rhea 9-node same-claim M1; synthetic needle pack",
               "non_gating": True, "primary": "VOID", "second": "VOID", "collections": {}}
    B = {}
    for arm in ("OFF1", "OFF2", "ON1", "ON2"):
        recs, bad, counts = i2.load_records(str(out / arm))
        why = []
        if len(recs) != 214 or bad or any(counts[p] != n for p, n in i2.PASSES):
            why.append(f"records {len(recs)}/214; pass counts {counts}; invalid {len(bad)}")
        boot='B1' if arm.startswith('ON') else 'A1'
        status=statuses[boot]
        evidence, engine_why = accuracy_evidence(counters[boot], arm, status["control_files"], False, status.get("control_aliases"))
        collection=next(r for r in status['collections'] if r['arm']==arm)
        aliases=status.get('control_aliases',{})
        groups={f'group{i+1}':[p for p,c in aliases.items() if c==ctl] for i,ctl in enumerate(status['control_files'])}
        _,m1_why,_,_=proof(m1[boot],{'arm':'accuracy-'+arm,'start':collection['start'],'end':collection.get('end',collection['start'])},groups,boot=='B1')
        engine_why.extend(m1_why)
        why.extend(engine_why)
        cold = []
        for name in ("T1", "L"):
            path = out / arm / "client" / (name + ".jsonl")
            if path.exists():
                cold.extend(json.loads(line) for line in path.open())
        known = [r for r in cold if isinstance(r.get("cached_tokens"), (int, float))]
        if len(known) != 114:
            why.append(f"cold cache isolation unverified: cached_tokens reported for {len(known)}/114 cold records")
        if any(r["cached_tokens"] > 0 for r in known):
            why.append("cold T1/L unexpectedly reuse cached tokens across collection namespaces")
        summary["collections"][arm] = {"records": len(recs), "pass_counts": counts, "reasons": why,
                                               "effective_engine_routes": evidence, "valid": not why}
        B[arm] = recs
    if any(x["reasons"] for x in summary["collections"].values()):
        return summary, ["PRIMARY VOID: incomplete records, unverified cold state, or missing/mixed engine route evidence."]
    o1, o2 = B["OFF1"], B["OFF2"]
    ids = sorted(o1)
    if any(sorted(b) != ids for b in B.values()):
        summary["reason"] = "item ids differ across collections"
        return summary, ["PRIMARY VOID: item ids differ."]
    gids = [(g, [i for i in ids if o1[i]["cls"] in classes]) for g, classes in i2.GROUPS]
    r1, r2 = (sum(o[i]["right"] for i in ids) for o in (o1, o2))
    mvs = {a: [i for i in ids if i2.moved(B[a], o1, o2, i)] for a in ("ON1", "ON2")}
    both = sorted(set(mvs["ON1"]) & set(mvs["ON2"]))
    changed = sorted({i for a in mvs for i in mvs[a] if B[a][i]["right"] != o1[i]["right"]})
    drops = {a: r1 - sum(B[a][i]["right"] for i in ids) for a in mvs}
    bar = max(1, abs(r1 - r2))
    groups = {g: {"n": len(gids_), "both_moved": len(set(both) & set(gids_)),
                  "second_allowance": math.ceil(len(gids_) / 100)} for g, gids_ in gids}
    summary.update(primary="FAIL" if both or changed or any(n > bar for n in drops.values()) else "PASS",
                   second="FAIL" if changed or any(v["both_moved"] > v["second_allowance"] for v in groups.values())
                   or any(n > 1 for n in drops.values()) else "PASS", both_moved=both,
                   moved_answer_changed=changed, moved=mvs, correct_off1=r1, correct_off2=r2,
                   correct_drop=drops, correct_drop_allowance=bar, groups=groups)
    output = []
    for arm in mvs:
        i2.beside(arm, B[arm], o1, o2, gids, output, flips)
    output.insert(0, "PRIMARY M1: " + summary["primary"] + "; SECOND (reported only): " + summary["second"])
    return summary, output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine-log-root", required=True)
    ap.add_argument("--flips", type=int, default=100000)
    a = ap.parse_args()
    out = Path(a.out)
    try:
        summary, output = read(out, a.engine_log_root, a.flips)
    except Exception as exc:
        summary, output = {"primary": "VOID", "non_gating": True, "error": repr(exc)}, ["PRIMARY VOID: " + repr(exc)]
    (out / "READ.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "READ.txt").write_text("\n".join(output) + "\n")
    print("\n".join(output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
