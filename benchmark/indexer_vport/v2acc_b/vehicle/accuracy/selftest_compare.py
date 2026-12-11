#!/usr/bin/env python3
"""Focused CPU known-answer fixtures for the registered reader; no endpoint use."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).parent
spec = importlib.util.spec_from_file_location("v2acc_compare", ROOT / "compare.py")
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


def fixture(directory, meta):
    (directory / "meta.json").write_text(json.dumps(meta))
    driver, logs = [{"event":"start","epoch":999}], []
    for i, arm in enumerate(reader.ARMS):
        t = 1000 + 100*i
        path = directory / arm / "eval_pre/tok"
        path.mkdir(parents=True)
        (path / "DONE.json").write_text(json.dumps({"rc":0,"skipped":[],"model":"fixture"}))
        probe = {"status":200,"tokens":[" ","271828"],"logprobs":[-.1,-.1],
                 "top":[[" ",-.1],["271828",-.1]],"completion_tokens":2,
                 "prompt_tokens":30,"cached_tokens":0,"t_start":t+1,"t_end":t+2}
        (path / "probe.json").write_text(json.dumps(probe))
        for name, classes in reader.PASSES.items():
            rows = []
            for q in meta["list"]:
                if q["cls"] not in classes:
                    continue
                rows.append({"pass":name,"id":q["id"],"cls":q["cls"],"status":200,
                             "tokens":[" ",q["answer"]],"logprobs":[-.1,-.1],
                             "top":[[" ",-.1],[q["answer"],-.1]],"completion_tokens":2,
                             "prompt_len":q["tokens"],"prompt_tokens":q["tokens"],
                             "cached_tokens":0 if name in ("T1","L") else q["tokens"]-64,
                             "answer":q["answer"],"answer_ok":True,"text":" "+q["answer"],
                             "t_start":t+1,"t_end":t+2})
            (path / (name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
        driver += [{"event":"flushed","arm":arm,"epoch":t,"response":"Cache flushed.\n"},
                   {"event":"arm_start","arm":arm,"epoch":t+.1},
                   {"event":"arm_end","arm":arm,"epoch":t+8,"rc":0}]
        for stage in range(8):
            event = {"arm":arm,"indexer":"vport2" if arm=="v2" else "","h8":False,
                     "stage":stage,"pid":100+stage,"counts":{"indexer_calls":
                     {"vport2":1 if arm=="v2" else 0,"served":2}}}
            logs += [dict(event,event="STAT",utc=t+2),dict(event,event="END_ARM",utc=t+9)]
    driver += [{"event":"final_dump","epoch":1209.1,"counted":False,"status":200},
               {"event":"done","epoch":1209.2}]
    (directory/"driver.jsonl").write_text("".join(json.dumps(r)+"\n" for r in driver))
    write_logs(directory,logs)


def write_logs(directory, rows):
    (directory/"server.log").write_text("".join("[k31-r1210] "+json.dumps(r)+"\n" for r in rows))


def change_logs(directory, mutate):
    path = directory/"server.log"
    rows = [json.loads(l.split("[k31-r1210] ",1)[1]) for l in path.read_text().splitlines()]
    write_logs(directory, mutate(rows))


def change_driver(directory, mutate):
    path = directory/"driver.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(r)+"\n" for r in mutate(rows)))


def change_probe(directory, mutate):
    path = directory/"v2/eval_pre/tok/probe.json"
    row = json.loads(path.read_text())
    mutate(row)
    path.write_text(json.dumps(row))


def change_records(directory, mutate):
    path = directory/"v2/eval_pre/tok/TT.r1.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    mutate(rows)
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meta",type=Path,default=ROOT.parents[3]/"accuracy/pack/prompts.meta.json")
    a = p.parse_args()
    original = json.loads(a.meta.read_text())
    selected = [q for q in original["list"] if q["cls"] in ("T1","T2","T3","L") and 32768<=q["tokens"]<=131072]
    assert len(selected)==117
    meta = {"list":selected}
    cases = [
        ("baseline",lambda d:None,0,""),
        ("missing_pid",lambda d:change_logs(d,lambda rs:[{k:v for k,v in r.items() if k!="pid"} for r in rs]),2,"missing/invalid pid"),
        ("pre_request_v2_snapshot",lambda d:change_logs(d,lambda rs:[dict(r,utc=1) if r["arm"]=="v2" else r for r in rs]),2,"no V2 calls in first60s"),
        ("failed_driver_rc",lambda d:change_driver(d,lambda rs:[dict(r,rc=9) if r["event"]=="arm_end" else r for r in rs]),2,"arm_end rc"),
        ("missing_arm_end",lambda d:change_driver(d,lambda rs:[r for r in rs if not(r["event"]=="arm_end" and r["arm"]=="off2")]),2,"arm_end"),
        ("missing_driver_done",lambda d:change_driver(d,lambda rs:[r for r in rs if r["event"]!="done"]),2,"final done"),
        ("bad_probe",lambda d:change_probe(d,lambda r:r.update(logprobs=[float("nan")],tokens=["a"],completion_tokens=99)),2,"v2/probe"),
        ("missing_probe_top1",lambda d:change_probe(d,lambda r:r.pop("top")),2,"top1 logprobs"),
        ("missing_counted_top1",lambda d:change_records(d,lambda rs:[r.pop("top") for r in rs]),2,"top1 logprobs"),
        ("truncated_counted_top1",lambda d:change_records(d,lambda rs:rs[0].update(top=rs[0]["top"][:1])),2,"top1 logprobs"),
        ("missing_prompt_tokens",lambda d:change_records(d,lambda rs:rs[0].pop("prompt_tokens")),2,"prompt_tokens"),
        ("nonfinite_prompt_tokens",lambda d:change_records(d,lambda rs:rs[0].update(prompt_tokens=float("nan"))),2,"prompt_tokens"),
        ("rejected_flush",lambda d:change_driver(d,lambda rs:[dict(r,response="Flush cache failed") if r["event"]=="flushed" else r for r in rs]),2,"successful flush"),
        ("flush_before_prev_done",lambda d:change_driver(d,lambda rs:[dict(r,epoch=1005) if r["event"]=="flushed" and r["arm"]=="v2" else r for r in rs]),2,"flush before previous"),
        ("missing_log",lambda d:(d/"server.log").unlink(),2,"cannot read server log"),
        ("missing_record_id",lambda d:change_records(d,lambda rs:rs[0].pop("id")),2,"ids/count mismatch"),
        ("missing_counter_container",lambda d:change_logs(d,lambda rs:[{k:v for k,v in r.items() if k!="counts"} if r["arm"]=="off1" else r for r in rs]),2,"counter container"),
        ("missing_final_off2_counter",lambda d:change_logs(d,lambda rs:[r for r in rs if not(r["arm"]=="off2" and r["event"]=="END_ARM")]),2,"END_ARM totals"),
        ("served_fallback",lambda d:(d/"server.log").write_text((d/"server.log").read_text()+"SGLANG_DSA_FUSED_INDEXER_TOPK: build failed, using the unfused path\n"),2,"fell back"),
    ]
    for name,mutate,expected,reason in cases:
        with tempfile.TemporaryDirectory(prefix="v2acc-reader-") as temp:
            d = Path(temp)
            fixture(d,meta)
            mutate(d)
            result = subprocess.run([sys.executable,"-I","-B",str(ROOT/"compare.py"),"--run",str(d),
                                     "--meta",str(d/"meta.json"),"--server-log",str(d/"server.log"),"--out",str(d/"read")],
                                    capture_output=True,text=True)
            if result.returncode != expected:
                raise AssertionError(f"{name}: rc {result.returncode} expected {expected}: {result.stderr} {result.stdout}")
            read = json.loads((d/"read/result.json").read_text())
            if reason and not any(reason in s for s in read["invalid"]):
                raise AssertionError(f"{name}: expected reason {reason!r}, got {read['invalid']}")
            if name=="baseline":
                assert [read["groups"][g]["n"] for g in reader.GROUPS] == [61,97,36,56]
                assert read["groups"]["first"]["literal_pairs"]["off1"]["tail_identical"]==1
            print(name+": "+read["verdict"])
    print(f"PASS: {len(cases)} focused CPU fixtures; all temporary fixtures removed; no GPU/endpoint calls")


if __name__ == "__main__":
    main()
