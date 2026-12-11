#!/usr/bin/env python3
"""Read the task-owned V2 protocol; standard library only, no GPU operations.

This reports the token/engagement verdict. The overall result additionally
requires the separately recorded step-1 GPU top-k equality proof.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import time

ROOT = Path(__file__).parent
SOURCE = ROOT / "source/acc_compare_pd_idx4a3.py"
SOURCE_SHA = "a9414e2c1fa78af55194df36649bc4a8e837adee17f0f028f8db26a69b695c22"
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
    raise RuntimeError("pinned source reader hash mismatch")
spec = importlib.util.spec_from_file_location("original_compare", SOURCE)
upstream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upstream)
PASSES = {"T1": ("T1",), "L": ("L",), "T2": ("T2",), "L.r1": ("L",),
          "T3": ("T3",), "L.c": ("L",), "TT.r1": ("T2", "T3")}
GROUPS = {"first": ("T2", "T3"), "rehit_c1": ("L.r1", "TT.r1"),
          "rehit_c32": ("L.c",), "cold": ("T1", "L")}
ARMS = ("off1", "v2", "off2")
NAMES = ("c12.t3", "c34.t3")


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def response_errors(record, label):
    """Require the actual token and top-1 data used by the registered metrics."""
    invalid = []
    if not isinstance(record, dict):
        return [label + ": response is not an object"]
    if record.get("status") != 200 or record.get("error"):
        invalid.append(label + ": failed request")
    toks, lps, tops = record.get("tokens"), record.get("logprobs"), record.get("top")
    if not isinstance(toks, list) or not 2 <= len(toks) <= 64 or not all(isinstance(x, str) for x in toks):
        invalid.append(label + ": missing/invalid output tokens")
    n = len(toks) if isinstance(toks, list) else 0
    if not isinstance(lps, list) or len(lps) != n or not all(finite_number(x) for x in lps):
        invalid.append(label + ": missing/invalid token logprobs")
    if type(record.get("completion_tokens")) is not int or record["completion_tokens"] != n:
        invalid.append(label + ": completion count mismatch")
    if (not isinstance(tops, list) or len(tops) != n or not n or
        not all(isinstance(top, list) and len(top) == 2 and isinstance(top[0], str)
                and finite_number(top[1]) for top in tops)):
        invalid.append(label + ": missing/invalid top1 logprobs")
    if type(record.get("prompt_tokens")) is not int or record["prompt_tokens"] <= 0:
        invalid.append(label + ": missing/invalid prompt_tokens")
    return invalid


def distribution(rows, key):
    vs = sorted(r[key] for r in rows if r.get(key) is not None)
    if not vs:
        return {"n": 0}
    return {"n": len(vs), "p50": vs[min(len(vs)-1, int(.5*len(vs)))],
            "p99": vs[min(len(vs)-1, int(.99*len(vs)))], "max": vs[-1],
            "p99_kth_largest": len(vs)-min(len(vs)-1, int(.99*len(vs)))}


def judge_group(test, floor, name):
    """Returns unrounded group evidence and accuracy failures."""
    failed = []
    num = {"n": len(test), "floor_n": len(floor), "count_allowed": math.ceil(len(test)/100)}
    for key in ("identical", "tail_identical"):
        tv, fv = ([r[key] for r in rows if r.get(key) is not None] for rows in (test, floor))
        if not tv or not fv:
            num[key] = {"test_n": len(tv), "floor_n": len(fv)}
            continue
        t, f = sum(tv)/len(tv), sum(fv)/len(fv)
        num[key] = {"test": t, "floor": f, "bar": f-.05, "test_count": sum(tv),
                    "floor_count": sum(fv), "test_n": len(tv), "floor_n": len(fv)}
        if t < f-.05:
            failed.append(f"{name}/{key}: {sum(tv)}/{len(tv)} < {sum(fv)}/{len(fv)} - .05")
    for key in ("d1", "d2", "mad"):
        t, f = distribution(test, key), distribution(floor, key)
        v = {"test": t, "floor": f}
        num[key] = v
        if not t["n"] or not f["n"]:
            continue
        for q, mult, offset in (("p50", 1.5, .002), ("p99", 2, .01)):
            bar = mult*f[q]+offset
            v[q+"_bar"] = bar
            if t[q] > bar:
                failed.append(f"{name}/{key}/{q}: {t[q]} > {bar}")
        outliers = [r for r in test if r.get(key) is not None and r[key] > f["max"]]
        v["above_floor_max"] = [{"pass": r["pass"], "id": r["id"], "distance": r[key],
                                  "vs_off1": r.get(key+"_off1"), "vs_off2": r.get(key+"_off2"),
                                  "v2_right": r["ok_x"], "off1_right": r["ok_y"],
                                  "off2_right": r["ok_off2"]} for r in outliers]
        v["count_is_gate"] = key in ("d1", "d2")
        if key in ("d1", "d2"):
            if len(outliers) > num["count_allowed"]:
                failed.append(f"{name}/{key}/count: {len(outliers)} > {num['count_allowed']}")
            for r in outliers:
                if r["ok_y"] and r["ok_off2"] and not r["ok_x"]:
                    failed.append(f"{name}/{key}/outlier_answer: {r['pass']}/{r['id']}")
    lost = [r for r in test if not r["ok_x"] and r["ok_y"] and r["ok_off2"]]
    gained = [r for r in test if r["ok_x"] and not r["ok_y"] and not r["ok_off2"]]
    flips = sum(r["ok_x"] != r["ok_y"] for r in floor)
    num["answers"] = {"lost": len(lost), "gained": len(gained), "floor_flips": flips,
                      "bar": max(1, flips), "right_v2": sum(r["ok_x"] for r in test),
                      "right_off1": sum(r["ok_y"] for r in test),
                      "right_off2": sum(r["ok_off2"] for r in test)}
    if len(lost)-len(gained) > max(1, flips):
        failed.append(f"{name}/answers: lost {len(lost)} - gained {len(gained)} > {max(1,flips)}")
    lost_cache = [r for r in test if r["cached_x"] < min(r["cached_y"],r["cached_off2"])-64]
    cache_floor = sum(abs(r["cached_x"]-r["cached_y"]) > 64 for r in floor)
    num["cache"] = {"lost": [{"pass":r["pass"],"id":r["id"]} for r in lost_cache],
                    "floor_diffs": cache_floor, "bar":cache_floor+num["count_allowed"]}
    if len(lost_cache) > num["cache"]["bar"]:
        failed.append(f"{name}/cache: {len(lost_cache)} > {num['cache']['bar']}")
    return num, failed


def load_records(run, meta):
    data, invalid, evidence = {}, [], {}
    expected = {name: [p["id"] for p in meta["list"] if p["cls"] in cls]
                for name, cls in PASSES.items()}
    for arm in ARMS:
        d = run / arm / "eval_pre/tok"
        data[arm], evidence[arm] = {}, {}
        try:
            done = json.loads((d / "DONE.json").read_text())
            if not isinstance(done, dict):
                raise ValueError("DONE is not an object")
            if type(done.get("rc")) is not int or done["rc"] != 0 or done.get("skipped"):
                invalid.append(f"{arm}: unsuccessful DONE")
            evidence[arm]["done"] = done
        except (OSError, ValueError) as e:
            invalid.append(f"{arm}: missing/invalid DONE: {e}")
        try:
            probe = json.loads((d / "probe.json").read_text())
            if not isinstance(probe, dict):
                raise ValueError("probe is not an object")
            invalid.extend(response_errors(probe, f"{arm}/probe"))
            if not finite_number(probe.get("t_start")):
                invalid.append(f"{arm}/probe: missing/invalid t_start")
        except (OSError, ValueError):
            invalid.append(f"{arm}: missing/invalid probe")
        for name in PASSES:
            try:
                records = [json.loads(line) for line in (d / (name + ".jsonl")).read_text().splitlines() if line]
                if not all(isinstance(r, dict) for r in records):
                    raise ValueError("request record is not an object")
            except (OSError, ValueError) as e:
                invalid.append(f"{arm}/{name}: missing/invalid records: {e}")
                records = []
            data[arm][name] = records
            ids = [r.get("id") for r in records]
            if not all(isinstance(ident, str) for ident in ids) or sorted(ids) != sorted(expected[name]):
                invalid.append(f"{arm}/{name}: ids/count mismatch, got {len(ids)}, want {len(expected[name])}")
            for r in records:
                label = f"{arm}/{name}/{r.get('id')}"
                invalid.extend(response_errors(r, label))
                if type(r.get("cached_tokens")) is not int:
                    invalid.append(label + ": missing cached_tokens")
                elif name in ("T1", "L") and r["cached_tokens"] > 128:
                    invalid.append(label + f": cold cached tokens {r['cached_tokens']} > 128")
                if r.get("prompt_len") != next((p["tokens"] for p in meta["list"] if p["id"] == r.get("id")), None):
                    invalid.append(label + ": prompt length mismatch")
            evidence[arm][name] = {"requests": len(records), "answers_right": sum(bool(r.get("answer_ok")) for r in records),
                                  "cached_tokens": sum(r.get("cached_tokens") or 0 for r in records),
                                  "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in records),
                                  "full_rehits": sum((r.get("cached_tokens") or 0) >= (r.get("prompt_tokens") or 0)-128 for r in records)}
    for name in PASSES:
        for ident in expected[name]:
            recs = [next((r for r in data[arm][name] if r.get("id") == ident), {}) for arm in ARMS]
            if len({r.get("prompt_tokens") for r in recs}) != 1:
                invalid.append(f"{name}/{ident}: prompt_tokens differ between arms")
    return data, invalid, evidence


def engagement(run, logs, stages):
    invalid, ev = [], {}
    try:
        driver = [json.loads(l) for l in (run/"driver.jsonl").read_text().splitlines() if l]
    except (OSError,ValueError):
        return {"invalid":["missing/invalid driver.jsonl"]}
    if any(not isinstance(r, dict) or not finite_number(r.get("epoch")) for r in driver):
        return {"invalid":["driver has missing/invalid event timestamp"]}
    starts = {r.get("arm"): r["epoch"] for r in driver if r.get("event") == "arm_start"}
    ends = {r.get("arm"): r["epoch"] for r in driver if r.get("event") == "arm_end"}
    order = [r.get("arm") for r in driver if r.get("event") == "arm_start"]
    if order != list(ARMS):
        invalid.append(f"driver arm order {order} != {list(ARMS)}")
    end_order = [r.get("arm") for r in driver if r.get("event") == "arm_end"]
    if end_order != list(ARMS):
        invalid.append(f"driver arm_end order {end_order} != {list(ARMS)}")
    completed = [r for r in driver if r.get("event") == "done"]
    if (len(completed) != 1 or driver[-1] != completed[0] or
        completed[0]["epoch"] < ends.get("off2", math.inf)):
        invalid.append("driver missing/invalid final done event")
    for arm in ARMS:
        fl = [r for r in driver if r.get("event") == "flushed" and r.get("arm") == arm]
        if (len(fl) != 1 or fl[0]["epoch"] > starts.get(arm,0) or
            not isinstance(fl[0].get("response"), str) or not fl[0]["response"].startswith("Cache flushed.")):
            invalid.append(f"{arm}: missing pre-arm successful flush")
        ending = [r for r in driver if r.get("event") == "arm_end" and r.get("arm") == arm]
        if len(ending) != 1 or type(ending[0].get("rc")) is not int or ending[0]["rc"] != 0:
            invalid.append(f"{arm}: missing/unsuccessful arm_end rc")
        if starts.get(arm,math.inf) > ends.get(arm,-math.inf):
            invalid.append(f"{arm}: arm_end precedes arm_start")
        if arm != "off1":
            previous = ARMS[ARMS.index(arm)-1]
            if len(fl) == 1 and ends.get(previous,math.inf) > fl[0]["epoch"]:
                invalid.append(f"{arm}: flush before previous arm completed")
    events = []
    for path in logs:
        try:
            lines = path.read_text(errors="replace").splitlines()
        except OSError as error:
            invalid.append(f"{path}: cannot read server log: {error}")
            continue
        for i,line in enumerate(lines,1):
            if "SGLANG_DSA_FUSED_INDEXER_TOPK: build failed, using the unfused path" in line:
                invalid.append(f"{path}:{i}: served indexer fell back to unfused path")
            if "[k31-r1210] " not in line:
                continue
            try:
                obj = json.loads(line.split("[k31-r1210] ",1)[1])
                if not isinstance(obj, dict) or not finite_number(obj.get("utc")):
                    raise ValueError("missing/invalid control timestamp")
                obj.update(source=str(path),line=i)
                events.append(obj)
            except ValueError:
                invalid.append(f"{path}:{i}: malformed control event")
    pids = {s:set() for s in stages}
    for arm in ARMS:
        ev[arm] = {}
        mode = "vport2" if arm == "v2" else ""
        try:
            first_req = json.loads((run/arm/"eval_pre/tok/probe.json").read_text())["t_start"]
            if not finite_number(first_req):
                raise ValueError("nonfinite first request timestamp")
        except (OSError,ValueError,KeyError):
            invalid.append(f"{arm}: missing/invalid first request timestamp")
            first_req = math.inf
        if not starts.get(arm,math.inf) <= first_req <= ends.get(arm,-math.inf):
            invalid.append(f"{arm}: first request outside driver arm interval")
        arm_events = [r for r in events if r.get("arm") == arm]
        for r in events:
            if r.get("event") == "REJECTED" and starts.get(arm,0) <= r.get("utc",0) <= ends.get(arm,0):
                invalid.append(f"{arm}: REJECTED control {r.get('error')}")
        for stage in stages:
            rs = [r for r in arm_events if r.get("stage") == stage]
            if not rs:
                invalid.append(f"{arm}/stage{stage}: no counter evidence")
                continue
            for r in rs:
                if type(r.get("pid")) is not int or r["pid"] <= 0:
                    invalid.append(f"{arm}/stage{stage}: missing/invalid pid")
                else:
                    pids[stage].add(r["pid"])
                if r.get("indexer") != mode or r.get("h8") is not False:
                    invalid.append(f"{arm}/stage{stage}: wrong mode/h8 {r.get('indexer')}/{r.get('h8')}")
                if not isinstance(r.get("counts"), dict) or not isinstance(r["counts"].get("indexer_calls"), dict):
                    invalid.append(f"{arm}/stage{stage}: missing indexer counter container")
                    r["counts"] = {"indexer_calls":{}}
                calls = r["counts"]["indexer_calls"]
                if any(type(v) is not int or v < 0 for v in calls.values()):
                    invalid.append(f"{arm}/stage{stage}: invalid indexer counter value")
                    r["counts"]["indexer_calls"] = {}
            maximum = max((r.get("counts",{}).get("indexer_calls",{}).get("vport2",0) for r in rs),default=0)
            early = [r for r in rs if r.get("counts",{}).get("indexer_calls",{}).get("vport2",0)>0
                     and first_req <= r["utc"] <= first_req+60]
            if arm == "v2" and not early:
                invalid.append(f"{arm}/stage{stage}: no V2 calls in first60s")
            if arm != "v2" and maximum:
                invalid.append(f"{arm}/stage{stage}: V2 calls {maximum} != 0")
            final = [r for r in rs if r.get("event") == "END_ARM"]
            if len(final) != 1:
                invalid.append(f"{arm}/stage{stage}: missing/duplicate exact END_ARM totals")
            last = max(final or rs,key=lambda r:r.get("utc",0))
            ev[arm][str(stage)] = {"v2_calls_max":maximum,"last":last,
                                   "first_v2_seconds":min((r["utc"]-first_req for r in early),default=None)}
    for stage,ps in pids.items():
        if len(ps) != 1:
            invalid.append(f"stage{stage}: pid changed/missing {sorted(ps)}")
    ev["invalid"] = invalid
    return ev


def case_read(data, name, ident):
    recs = {arm: next(r for r in data[arm][name] if r["id"] == ident) for arm in ARMS}
    out = {"pass":name,"id":ident,"arms":{arm:{k:r.get(k) for k in
           ("prompt_tokens","cached_tokens","completion_tokens","answer","answer_ok","text")}
           for arm,r in recs.items()},"pairs":{}}
    for arm,r in recs.items():
        out["arms"][arm].update(tokens_1_2=r["tokens"][:2],chosen_logprobs_1_2=r["logprobs"][:2],top1_1_2=(r.get("top") or [])[:2])
    for x,y in (("v2","off1"),("v2","off2"),("off1","off2")):
        row = upstream.pair([recs[x]],[recs[y]])["rows"][0]
        out["pairs"][x+"_vs_"+y] = {k:row[k] for k in ("d1","d2","mad","first_same","same_prefix","identical")}
        out["pairs"][x+"_vs_"+y]["first_different_token_1based"] = None if row["identical"] else row["same_prefix"]+1
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--meta",type=Path,required=True)
    p.add_argument("--server-log",type=Path,action="append",required=True)
    p.add_argument("--stages",default="0,1,2,3,4,5,6,7")
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    meta = json.loads(a.meta.read_text())
    data,invalid,per_arm = load_records(a.run,meta)
    eng = engagement(a.run,a.server_log,[int(s) for s in a.stages.split(",")])
    invalid += eng["invalid"]
    res = {"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"protocol":"v1",
           "source_reader_sha256":SOURCE_SHA,"per_arm":per_arm,"engagement":eng,
           "invalid":invalid,"failures":[],"groups":{},"cases":[]}
    if not invalid:
        paired = {}
        for name in PASSES:
            def pairs(x,y):
                return [dict(r,**{"pass":name}) for r in upstream.pair(data[x][name],data[y][name])["rows"]]
            t1,t2,f = pairs("v2","off1"),pairs("v2","off2"),pairs("off1","off2")
            paired[name] = {"test":upstream.bracket(t1,t2),"floor":f,"off1":t1,"off2":t2}
        for group,members in GROUPS.items():
            rows = {key:[r for m in members for r in paired[m][key]] for key in ("test","floor","off1","off2")}
            num,failed = judge_group(rows["test"],rows["floor"],group)
            res["groups"][group] = num
            res["failures"] += failed
            for key in ("d1","d2","mad"):
                if not num[key]["test"]["n"] or not num[key]["floor"]["n"]:
                    invalid.append(f"{group}/{key}: no eligible metric samples")
            if not num["tail_identical"].get("test_n") or not num["tail_identical"].get("floor_n"):
                invalid.append(f"{group}/tail_identical: no eligible samples")
            num["literal_pairs"] = {arm:{"identical":sum(r["identical"] for r in rows[arm])/len(rows[arm]),
                "n":len(rows[arm]),
                "tail_n":sum(r.get("tail_identical") is not None for r in rows[arm]),
                "tail_identical_count":sum(r.get("tail_identical") is True for r in rows[arm]),
                "tail_identical":(sum(r.get("tail_identical") is True for r in rows[arm]) /
                                  sum(r.get("tail_identical") is not None for r in rows[arm]))
                                  if any(r.get("tail_identical") is not None for r in rows[arm]) else None,
                "first_token_same":sum(r["first_same"] for r in rows[arm]),
                **{k:distribution(rows[arm],k) for k in ("d1","d2","mad")}}
                for arm in ("off1","off2")}
        res["cases"] = [case_read(data,name,ident) for name in ("T3","TT.r1") for ident in NAMES]
        for case in res["cases"]:
            group = "first" if case["pass"] == "T3" else "rehit_c1"
            d2 = [case["pairs"]["v2_vs_"+arm]["d2"] for arm in ("off1","off2")]
            f = res["groups"][group]["d2"]
            eligible = all(v is not None for v in d2)
            case["read"] = {"group":group,"d2_eligible_against_both_off":eligible,
                            "d2_above_both_off_floor_max":eligible and min(d2)>f["floor"]["max"],
                            "d2_floor_max":f["floor"].get("max"),"d2_p99_bar":f.get("p99_bar"),
                            "d2_bracket_distance":min((v for v in d2 if v is not None),default=None),
                            "both_off_correct_v2_wrong":all(case["arms"][arm]["answer_ok"] for arm in ("off1","off2"))
                            and not case["arms"]["v2"]["answer_ok"],
                            "group_failures":[x for x in res["failures"] if x.startswith(group+"/")],
                            "causal_explanation":"Not established by output/logprob comparison."}
    res["verdict"] = "NO READ" if invalid else ("FAIL" if res["failures"] else "PASS")
    res["scope"] = "token and engagement gate only; overall PASS additionally requires separate step-1 GPU equality PASS"
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"result.json").write_text(json.dumps(res,indent=2)+"\n")
    lines = [f"V2 TOKEN/ENGAGEMENT: {res['verdict']}",res["scope"],*invalid,*res["failures"],
             "","| Arm | Requests | Correct | Cached / prompt tokens |","| --- | ---: | ---: | --- |"]
    for arm in ARMS:
        ps = [v for k,v in per_arm[arm].items() if k in PASSES]
        lines.append(f"| {arm} | {sum(v['requests'] for v in ps)} | {sum(v['answers_right'] for v in ps)} | "
                     f"{sum(v['cached_tokens'] for v in ps)} / {sum(v['prompt_tokens'] for v in ps)} |")
    for g,n in res["groups"].items():
        lines.extend(["",f"{g}: n={n['n']}, allowed count={n['count_allowed']}",json.dumps(n,sort_keys=True)])
    (a.out/"result.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines[:3]))
    return 2 if invalid else (1 if res["failures"] else 0)


if __name__ == "__main__":
    raise SystemExit(main())
