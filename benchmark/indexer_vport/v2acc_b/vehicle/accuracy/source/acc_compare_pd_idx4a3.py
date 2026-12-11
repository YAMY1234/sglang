#!/usr/bin/env python3
"""k31-accuracy token check: the comparison of the boots (reads only; a copy of the port's pd7_ea_compare.py with the
tokens-2..64 test P2, the stage-release proof lines and --switch / --no-pool for the counted-candidate pair R2;
accuracy/PLAN.md section 2).

    acc_compare.py --off1 <logs> --on <logs> [--off2 <logs>] --meta <pack>/prompts.meta.json --out <dir>
                   [--switch r1 | none] [--no-pool on]

R1 (switch r1): OFF-1 / ON / OFF-2, ON = early send + stage release. R2 (switch none): --off1 cand1 --off2 cand2 --on ref
(the floor is the candidate's A/A, the test the reference against it); --no-pool on when the reference has no Atrium pool.
<logs> is a step's logs directory (the client's records in <logs>/eval_pre/tok/<pass>.jsonl, the prefill and decode logs,
atrium/). Three boots: the floor of every pass is OFF-1 against OFF-2 and the test is ON against OFF-1 (ON against OFF-2
is printed beside it). Two boots (no --off2): the floor of the re-hit passes is OFF-1's second run of them (L.r2 against
L.r1, TT.r2 against TT.r1) and the floor of the first executions is the twin chains against their base chains in OFF-1.

Per pair of runs and pass: share of requests whose output tokens are all the same; first-token top-1 logprob difference
(the token the prefill side computes) and second-token difference on requests with the same first token (the first
token decode computes from the transferred KV): p50 / p99 / max; mean absolute logprob difference over the tokens before
the outputs first differ; right answers.
Rule (port lead 12-01 18:46Z, 19:20Z): identical share >= floor - 5 points; p50 <= 1.5 x floor p50 + 0.002; p99 <= 2 x
floor p99 + 0.01; at most ceil(n / 100) requests above the floor's maximum (2 of 200), each listed, none turning a right
answer wrong; right answers of a pass ON >= OFF-1 - 1; no request with ON cached tokens < OFF-1 cached tokens - 64; the
re-hit passes cached >= prompt - 128 in every boot; 0 failed requests; the pool loads the design asks for seen in the
prefill log's per-request lines; the early-send proof lines in ON only. Prints the result's first line first.

acc_compare_pd_idx4a.py: acc_compare_pd.py c003dd27 plus --switch idx4a (ACC-PACK-EMU on the real form-A tree
e4b0d3d85f, lead 2026-12-03 10:5xZ): ON = SGLANG_K31_IDXFP4A=A on prefill and decode, OFF = the same tree with it unset;
the K31_IDXFP4A proof lines, the planes in the prefill pool and the pack lines are read per rank. Every other switch
reads exactly as c003dd27.

acc_compare_pd_idx4a2.py: acc_compare_pd_idx4a.py e80d15ba with idx-fp4b's answers (12-03 11:00Z): the decode's lines
(store role=D k4=0, no topk or PACK line, KV 708 B x its DSA layers in every boot; CHECK on D read with its -1 values and
reported, not judged); PACK lines only on ranks that had a host load, so they are not counted against the ranks; a boot
whose fused top-k build fell back to the unfused path (OFF included) is VOID.

acc_compare_pd_idx4a3.py: acc_compare_pd_idx4a2.py 7d054506 with the prefill CHECK rule made strict (G8C review
review-g8c-1203-1137Z.md f33e8fae: "accepts a CHECK line with bitwise=0 when mismatches132 equals inexact_rows" is a
leniency, since equal counts do not show the mismatching rows are the inexact ones): every prefill CHECK line must read
bitwise=1 (dsa_indexer.py:1683 at e4b0d3d85f: bad132 == 0 and bad68 <= 0), rows > 0, mismatches68 = 0."""
import argparse
import glob
import json
import math
import os
import re
import time

REHIT = ("L.r1", "L.c", "TT.r1", "L.r2", "TT.r2")
POOL_PASSES = ("T2", "T3", "L.r1", "L.c", "TT.r1", "L.r2", "TT.r2")  # passes whose prefix must come from the arenas
ANSI = re.compile(r"\x1b\[[0-9;]*m")
REQ = re.compile(r"ctx\.pp0 req rid=(\S+) prompt=(\d+) hit_pages=(\d+) gpu_pages=(\d+) host_pages=(\d+)(?:.*?parena_pages=(\d+))?(?:.*?state=(\d+))?")
EARLY_ON = "each stage sends a request's last KV chunk when its own forward of it completes"
EARLY_N = re.compile(r"PP PD prefill early send: (\d+) last chunks sent at forward completion; (\d+) results waited")
IDLE = re.compile(r"PD prefill idle pool: full used=(\d+) available=(\d+) evictable=(\d+) capacity=(\S+), mamba used=(\S+) "
                  r"available=(\S+), inflight=(\d+), holding deferred frees=(\d+), deferred settles=(\d+)")
RANK = re.compile(r"^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) PP(\d)\]")
IDX_ENG = re.compile(r"K31_IDXK4 ENGAGED site=(\w+) rank=(\d+)")
IDX_CHECK = re.compile(r"K31_IDXK4 CHECK rank=(\d+) pid=\d+ call=(\d+) .*?cells=(\d+) bad=(\d+) bitwise=(\d) stride_eq=(\d)")
IDX_DECL = re.compile(r"K31_IDXK4 (?:WQMX DECLINE|DECLINED site=\w+)[^:]*: ?(.*)")
EMU_ENG = re.compile(r"K31_IDX4EMU ENGAGED site=(\w+) form=(\w+)")
EMU_CHECK = re.compile(r"K31_IDX4EMU_CHECK site=(\w+) layer=(\d+) rows=(\d+) mismatches=(\d+) bitwise=(\d)")
EMU_COUNT = re.compile(r"K31_IDX4EMU_COUNT rank=(-?\d+)\b.*?\btick=(\w+)\b.*?\blayers=\[([^\]]*)\]")  # rank -1: the at-exit line  # the counter overlay (ACC-PACK-EMU note 2 (d))
EMU_LAYER = re.compile(r"(\d+):(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)")  # L:store calls/rows/keys moved/query calls/rows/moved
A4_ENG = re.compile(r"K31_IDXFP4A ENGAGED site=(\w+)")  # form A on the real tree (--switch idx4a)
A4_CHECK = re.compile(r"K31_IDXFP4A_CHECK site=(\w+) layer=(\d+) rows=(\d+) mismatches132=(-?\d+) mismatches68=(-?\d+) "
                      r"inexact_rows=(-?\d+) bitwise=(-?\d)")  # D prints -1 (no 68 B planes)
A4_PACK = re.compile(r"K31_IDXFP4A PACK rank=(-?\d+)\b")
A4_KV = re.compile(r"(\w+)=(-?[0-9][0-9.e+-]*|\w+)")
KV_ALLOC = re.compile(r"KV Cache is allocated\..*?#tokens: (\d+), KV size: ([\d.]+) GB")
A4_BAD = "the fused top-k cannot take this batch"  # risk (h): the fused top-k workspace refuses a served batch
A4_FALLBACK = "SGLANG_DSA_FUSED_INDEXER_TOPK: build failed, using the unfused path"  # dsa_indexer.py:323 at e4b0d3d85f
WORKER = re.compile(r"_w(\d+)\.")
TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
FWD_LINE = ("Prefill batch", "Decode batch")  # the scheduler's per-forward log lines: when a rank last served
LOG_TAG = re.compile(r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ?([^\]]*)\]")  # the logger's rank tag, e.g. "PP3" or "TP0 PP3"
STAGE_REL = re.compile(r"PP PD stage release: margin (-?\d+), (\{[^}]*\})")
FENCE_ON = "every KV transfer read waits for the forward that wrote its rows"
FENCE_N = re.compile(r"PP PD fence: (\{[^}]*\})")
BAD = ("failed on this stage after PP0 released it", "External linker load failed", "inflight queue differs from PP0's", "Prefill out of memory", "Prefill KV shortfall",
       "pp_lookup_mismatch", "pp_missing", "load_len_mismatch", "Can not alloc mamba cache", "proxy batch")
BAD_D = ("Decode transfer failed", "KVTransferError", "transfer timeout", "Lost connection with prefill")


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else None


def kth(n):
    """pct(v, 0.99) is the k-th largest of n values (k = 1: the maximum; n = 100 gives 1, n = 114 gives 2)."""
    return n - min(n - 1, int(0.99 * n)) if n else None


CLIENT_DIR = os.path.join("eval_pre", "tok")  # (--client-dir pd7-ea reads the port's GB300 --fast boots)
LOGS_GLOB = ""  # --logs-glob: a rig server's logs (e.g. 'server-*.log'), read as one role "agg" in place of the PD role logs


def role_logs(logs, role):
    if LOGS_GLOB:
        return sorted(glob.glob(os.path.join(logs, LOGS_GLOB))) if role == "agg" else []
    return sorted(glob.glob(os.path.join(logs, f"*_{role}_w*.out")))


def load_boot(logs):
    b = {"logs": logs, "passes": {}, "done": None}
    d = os.path.join(logs, CLIENT_DIR)
    for path in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        name = os.path.basename(path)[:-6]
        if name == "PAD":
            continue
        b["passes"][name] = [json.loads(l) for l in open(path) if l.strip()]
    try:
        b["done"] = json.load(open(os.path.join(d, "DONE.json")))
    except (OSError, ValueError):
        pass
    b["no_logprobs"] = os.path.exists(os.path.join(d, "NO_LOGPROBS.json"))
    # the prefill log: per-request pool lines of stage 0, the early-send lines per stage, idle pool lines, bad lines
    reqs, early_on, early_n, idle, bad, stage_stats, stage_rel = [], {}, {}, {}, {}, {}, {}
    fence_on, fence_n = {}, {}
    abort_lines = {}  # (late-kv 04:5xZ: the wave's abort lines; fence + stage release first run together in R1's ON / SR)
    for path in role_logs(logs, "agg" if LOGS_GLOB else "prefill"):
        with open(path, errors="replace") as f:
            for raw in f:
                line = ANSI.sub("", raw)
                m = REQ.search(line)
                if m:
                    reqs.append({"prompt": int(m[2]), "hit_pages": int(m[3]), "gpu_pages": int(m[4]), "host_pages": int(m[5]),
                                 "parena_pages": int(m[6] or 0), "state": int(m[7] or 0)})
                    continue
                if "PP PD fence: room" in line and "transfer chunks out after" in line:  # a drain timeout: rows freed with
                    abort_lines["fence drain timeouts"] = abort_lines.get("fence drain timeouts", 0) + 1  # chunks still out
                if "PD transfer timeout: room" in line:
                    abort_lines["transfer timeouts"] = abort_lines.get("transfer timeouts", 0) + 1
                r = RANK.match(line)
                if r:
                    k = int(r[2])
                    if EARLY_ON in line:
                        early_on[k] = early_on.get(k, 0) + 1
                    m = EARLY_N.search(line)
                    if m:
                        early_n[k] = (int(m[1]), int(m[2]), r[1])
                    if FENCE_ON in line:
                        fence_on[k] = fence_on.get(k, 0) + 1
                    m = FENCE_N.search(line)
                    if m:
                        import ast
                        try:
                            fence_n[k] = {"at": r[1], **ast.literal_eval(m[1])}
                        except (ValueError, SyntaxError):
                            pass
                    m = STAGE_REL.search(line)
                    if m:
                        import ast
                        try:
                            stage_rel[k] = {"at": r[1], "margin": int(m[1]), **ast.literal_eval(m[2])}
                        except (ValueError, SyntaxError):
                            pass
                    m = IDLE.search(line)
                    if m:
                        idle[k] = {"at": r[1], "used": int(m[1]), "available": int(m[2]), "mamba_used": m[5],
                                   "inflight": int(m[7]), "holding_deferred_frees": int(m[8]), "deferred_settles": int(m[9])}
                    if "ATRIUM_SGL P stage" in line and " stats {" in line:
                        try:
                            import ast
                            st = ast.literal_eval(line[line.index("{"):line.rindex("}") + 1])
                            stage_stats[k] = {x: v for x, v in st.items() if "wait" in x or "fail" in x or "flush" in x.lower()
                                              or x in ("lookups", "lookup_hits", "loads", "load_batches")}
                        except (ValueError, SyntaxError):
                            pass
                for w in BAD:
                    if w in line:
                        bad[w] = bad.get(w, 0) + 1
    b.update(reqs=reqs, early_on=early_on, early_n=early_n, idle=idle, bad=bad, stage_stats=stage_stats, stage_rel=stage_rel,
             fence_on=fence_on, fence_n=fence_n, abort_lines=abort_lines)
    bad_d, idx = {}, {"decode": {}, "prefill": {}, "check": [], "declines": {}}
    emu = {"eng": {}, "eng_role": {}, "forms": set(), "check": [], "untagged": 0, "count": {}, "last_fwd": {}}  # K31_IDX4EMU: a rank is a unique (log basename, rank tag)
    a4 = {"eng_role": {}, "detail": {}, "check": [], "pack": {}, "kv": {}, "untagged": 0, "bad": 0, "fb": 0}  # K31_IDXFP4A, same rank key
    for role in (("agg",) if LOGS_GLOB else ("decode", "prefill")):
        for path in role_logs(logs, role):
            with open(path, errors="replace") as f:
                for raw in f:
                    if role == "decode":
                        for w in BAD_D:
                            if w in raw:
                                bad_d[w] = bad_d.get(w, 0) + 1
                    if "batch" in raw and any(w in raw for w in FWD_LINE):
                        t = TS.match(raw)
                        if t:
                            emu["last_fwd"][os.path.basename(path)] = t[1]
                    if "K31_IDXFP4A" in raw or "KV Cache is allocated" in raw or A4_BAD in raw or A4_FALLBACK in raw:
                        tag = LOG_TAG.match(raw)
                        rk = f"{os.path.basename(path)}/{tag[1] if tag else '?'}"
                        a4["bad"] += A4_BAD in raw
                        a4["fb"] += A4_FALLBACK in raw
                        m = KV_ALLOC.search(raw)
                        if m:  # a rank prints its main pool and, on some stages, a draft ring: the largest is the main pool
                            if int(m[1]) > a4["kv"].get(rk, {}).get("tokens", -1):
                                a4["kv"][rk] = {"role": role, "tokens": int(m[1]), "gb": float(m[2])}
                        elif "K31_IDXFP4A" in raw:
                            a4["untagged"] += 0 if tag else 1
                            kv = dict(A4_KV.findall(raw.split("K31_IDXFP4A", 1)[1]))
                            m = A4_ENG.search(raw)
                            if m:
                                a4["eng_role"].setdefault(f"{role}/{m[1]}", set()).add(rk)
                                a4["detail"].setdefault(f"{role}/{m[1]}", {}).setdefault(rk, kv)  # the first line per rank and site
                            m = A4_CHECK.search(raw)
                            if m:
                                a4["check"].append({"rank": rk, "role": role, "site": m[1], "layer": int(m[2]), "rows": int(m[3]),
                                                    "mm132": int(m[4]), "mm68": int(m[5]), "inexact": int(m[6]), "bitwise": int(m[7])})
                            if A4_PACK.search(raw):
                                t = TS.match(raw)
                                a4["pack"].setdefault(rk, []).append({"ts": t[1] if t else None, "role": role, **kv})
                        continue
                    if "K31_IDX4EMU" in raw:
                        tag = LOG_TAG.match(raw)
                        rk = f"{os.path.basename(path)}/{tag[1] if tag else '?'}"
                        emu["untagged"] += 0 if tag else 1
                        m = EMU_ENG.search(raw)
                        if m:
                            emu["eng"].setdefault(m[1], set()).add(rk)
                            emu["eng_role"].setdefault(f"{role}/{m[1]}", set()).add(rk)
                            emu["forms"].add(m[2])
                        m = EMU_CHECK.search(raw)
                        if m:
                            emu["check"].append({"rank": rk, "role": role, "site": m[1], "layer": int(m[2]), "rows": int(m[3]),
                                                 "mismatches": int(m[4]), "bitwise": int(m[5])})
                        m = EMU_COUNT.search(raw)
                        if m:  # cumulative counters: the rank's last line in the log is kept
                            w = WORKER.search(os.path.basename(path))
                            t = TS.match(raw)
                            emu["count"][rk] = {"role": role, "worker": w[1] if w else os.path.basename(path), "rank": int(m[1]),
                                                "tick": m[2], "ts": t[1] if t else None, "file": os.path.basename(path),
                                                "tag": tag[1] if tag else None, "layers": {int(x[1]): [int(x[i]) for i in range(2, 8)]
                                                                         for x in EMU_LAYER.finditer(m[3])}}
                        continue
                    if "K31_IDXK4" not in raw:
                        continue
                    m = IDX_ENG.search(raw)
                    if m:
                        idx[role].setdefault(m[1], set()).add((os.path.basename(path), int(m[2])))
                    m = IDX_CHECK.search(raw)
                    if m:
                        idx["check"].append({"rank": int(m[1]), "call": int(m[2]), "cells": int(m[3]), "bad": int(m[4]),
                                             "bitwise": int(m[5]), "stride_eq": int(m[6])})
                    m = IDX_DECL.search(raw)
                    if m:
                        idx["declines"][m[1][:120]] = idx["declines"].get(m[1][:120], 0) + 1
    b["bad_decode"] = bad_d
    b["idxk4"] = {"decode": {k: len(v) for k, v in idx["decode"].items()}, "prefill": {k: len(v) for k, v in idx["prefill"].items()},
                  "check": idx["check"], "declines": idx["declines"]}
    b["idx4emu"] = {"eng": {k: len(v) for k, v in emu["eng"].items()}, "eng_by_role": {k: len(v) for k, v in emu["eng_role"].items()},
                    "forms": sorted(emu["forms"]), "check": emu["check"], "untagged": emu["untagged"], "count": emu["count"],
                    "last_fwd": emu["last_fwd"]}
    b["idx4a"] = {"eng_by_role": {k: len(v) for k, v in a4["eng_role"].items()}, "detail": a4["detail"], "check": a4["check"],
                  "pack": a4["pack"], "kv": a4["kv"], "untagged": a4["untagged"], "bad": a4["bad"], "fb": a4["fb"]}
    try:
        last = [json.loads(l) for l in open(os.path.join(logs, "atrium/service.stats"), errors="replace") if l.startswith("{")][-1]
        c = last.get("counters") or {}
        b["service"] = {k: v for k, v in c.items() if v and any(w in k for w in (
            "no_state_slots", "load_batches_failed", "not_quiet", "pp_lookup_mismatch", "pp_missing", "load_len_mismatch",
            "store_state_failed", "store_failed_writes", "store_skipped"))}
        b["service_all"] = {k: c.get(k) for k in ("admits", "plan_hits", "plan_misses", "held", "store_state_published")}
    except (OSError, ValueError, IndexError):
        b["service"] = None
    # every request of the boot in time order, matched to its stage-0 line by its prompt length (all lengths differ)
    allr = sorted((r for rs in b["passes"].values() for r in rs if not r.get("error")), key=lambda r: r["t_start"])
    lines = {}
    for q in reqs:
        lines.setdefault(q["prompt"], []).append(q)
    off = 0
    for cand in (0, 1, -1, 2):  # (the server may count a BOS token)
        if sum((r.get("prompt_tokens") or r["prompt_len"]) + cand in lines for r in allr) > 0.8 * max(1, len(allr)):
            off = cand
            break
    seen = {}
    for r in allr:
        n = (r.get("prompt_tokens") or r["prompt_len"]) + off
        k = seen.get(n, 0)
        seen[n] = k + 1
        r["pool"] = lines[n][k] if n in lines and k < len(lines[n]) else None
    b["req_offset"] = off
    return b


def pair(x, y):
    """Statistics of two runs of one pass (lists of records), matched by prompt id."""
    ya = {r["id"]: r for r in y}
    rows = []
    for r in x:
        s = ya.get(r["id"])
        if s is None or r.get("error") or s.get("error") or not r.get("logprobs") or not s.get("logprobs"):
            continue
        ta, tb = r["tokens"], s["tokens"]
        same = 0
        while same < min(len(ta), len(tb)) and ta[same] == tb[same]:
            same += 1

        def top(rec, i):
            t = (rec.get("top") or [None] * (i + 1))[i] if i < len(rec.get("top") or []) else None
            return t[1] if t else rec["logprobs"][i]
        d1 = abs(top(r, 0) - top(s, 0))
        d2 = abs(top(r, 1) - top(s, 1)) if same >= 1 and len(ta) > 1 and len(tb) > 1 else None
        n = max(1, same)
        mad = sum(abs(r["logprobs"][i] - s["logprobs"][i]) for i in range(min(n, len(ta), len(tb)))) / n
        tail = (ta[1:] == tb[1:]) if same >= 1 else None  # P2: tokens 2..64 (token 1 is prefill-local)
        rows.append({"id": r["id"], "cls": r["cls"], "identical": ta == tb, "tail_identical": tail, "same_prefix": same,
                     "d1": d1, "d2": d2, "mad": mad,
                     "first_same": same >= 1, "ok_x": r["answer_ok"], "ok_y": s["answer_ok"], "answer": r["answer"],
                     "text_x": (r.get("text") or "")[:160], "text_y": (s.get("text") or "")[:160],
                     "cached_x": r.get("cached_tokens"), "cached_y": s.get("cached_tokens")})
    if not rows:
        return {"n": 0, "rows": []}

    def dist(key):
        v = [w[key] for w in rows if w[key] is not None]
        return {"n": len(v), "p50": pct(v, 0.5), "p99": pct(v, 0.99), "max": max(v) if v else None, "p99_kth_largest": kth(len(v))}
    return {"n": len(rows), "identical_pct": round(100 * sum(w["identical"] for w in rows) / len(rows), 2),
            "first_token_same_pct": round(100 * sum(w["first_same"] for w in rows) / len(rows), 2),
            "d1": dist("d1"), "d2": dist("d2"), "mad": dist("mad"),
            "right_x": sum(w["ok_x"] for w in rows), "right_y": sum(w["ok_y"] for w in rows), "rows": rows}


GROUPS = (("first executions on a pool prefix (T2, T3)", ("T2", "T3")), ("re-hits, concurrency 1 (L.r1, TT.r1)", ("L.r1", "TT.r1")),
          ("re-hits, concurrency 32 (L.c)", ("L.c",)), ("cold (T1, L)", ("T1", "L")))


def dist(rows, key):
    v = [w[key] for w in rows if w.get(key) is not None]
    return {"n": len(v), "p50": pct(v, 0.5), "p99": pct(v, 0.99), "max": max(v) if v else None, "p99_kth_largest": kth(len(v))}


def bracket(r1, r2):
    """ON against both OFF boots, per request: the smaller of its two differences (how far ON is from the nearer OFF
    boot), identical when it equals either. r1 = rows of ON against OFF-1, r2 = of ON against OFF-2 (None: two boots)."""
    if r2 is None:
        return [dict(w, d1_off1=w["d1"], d2_off1=w["d2"], mad_off1=w["mad"], identical_off1=w["identical"],
                     tail_off1=w.get("tail_identical")) for w in r1]
    b = {w["id"]: w for w in r2}
    out = []
    for w in r1:
        o = b.get(w["id"])
        if o is None:
            continue
        x = dict(w, d1_off1=w["d1"], d2_off1=w["d2"], mad_off1=w["mad"], d1_off2=o["d1"], d2_off2=o["d2"], mad_off2=o["mad"],
                 ok_off2=o["ok_y"], text_off2=o["text_y"], cached_off2=o["cached_y"], identical_off1=w["identical"],
                 identical_off2=o["identical"], tail_off1=w.get("tail_identical"), tail_off2=o.get("tail_identical"))
        x["d1"], x["mad"] = min(w["d1"], o["d1"]), min(w["mad"], o["mad"])
        ds = [v for v in (w["d2"], o["d2"]) if v is not None]
        x["d2"] = min(ds) if ds else None
        x["identical"] = w["identical"] or o["identical"]
        tails = [v for v in (w.get("tail_identical"), o.get("tail_identical")) if v is not None]
        x["tail_identical"] = any(tails) if tails else None
        out.append(x)
    return out


def literal(rows, which):
    """ACC-PACK-EMU note 2 (a): ON against ONE OFF boot, from bracket rows ('off1': the line of record; 'off2': printed
    beside). Every line then reads that boot alone, the answer and pool-hit lines included."""
    out = []
    for w in rows:
        y = dict(w, d1=w[f"d1_{which}"], d2=w[f"d2_{which}"], mad=w[f"mad_{which}"], identical=w[f"identical_{which}"],
                 tail_identical=w[f"tail_{which}"])
        if which == "off2":
            y.update(ok_y=w["ok_off2"], cached_y=w["cached_off2"], text_y=w["text_off2"])
        y["ok_off2_seen"], y["cached_off2_seen"] = y.pop("ok_off2", None), y.pop("cached_off2", None)
        out.append(y)
    return out


def judge(test, floor, name):
    """The rule of one group. test = bracket rows (ON), floor = rows of the OFF pair. Returns (problems, numbers, rows
    above the floor's maximum)."""
    probs, over_all = [], []
    if not test or not floor:
        return [f"{name}: no comparable requests (ON {len(test)}, floor {len(floor)})"], {}, over_all
    ti = round(100 * sum(w["identical"] for w in test) / len(test), 2)
    fi = round(100 * sum(w["identical"] for w in floor) / len(floor), 2)
    num = {"n": len(test), "floor_n": len(floor), "identical_pct": ti, "floor_identical_pct": fi,
           "right_on": sum(w["ok_x"] for w in test), "right_off1": sum(w["ok_y"] for w in test)}
    if ti < fi - 5:
        probs.append(f"{name}: identical outputs {ti} % under the floor's {fi} % - 5")
    tt = [w["tail_identical"] for w in test if w.get("tail_identical") is not None]
    ft = [w["tail_identical"] for w in floor if w.get("tail_identical") is not None]
    if tt and ft:  # P2 (PLAN.md section 2): the PD gate
        tp, fp = round(100 * sum(tt) / len(tt), 2), round(100 * sum(ft) / len(ft), 2)
        num.update(tail_identical_pct=tp, floor_tail_identical_pct=fp, tail_n=len(tt), floor_tail_n=len(ft))
        if tp < fp - 5:
            probs.append(f"{name}: tokens 2..64 identical (same first token) {tp} % under the floor's {fp} % - 5")
    for key, label in (("d1", "first-token"), ("d2", "second-token"), ("mad", "mean abs")):
        t, f = dist(test, key), dist(floor, key)
        lit = dist(test, key + "_off1")
        num[key] = {"on": t, "floor": f, "on_vs_off1": lit}
        if not t["n"] or not f["n"]:
            continue
        if t["p50"] > 1.5 * f["p50"] + 0.002:
            probs.append(f"{name}: {label} logprob difference p50 {t['p50']:.4f} over 1.5 x floor {f['p50']:.4f} + 0.002")
        if t["p99"] > 2 * f["p99"] + 0.01:
            probs.append(f"{name}: {label} logprob difference p99 {t['p99']:.4f} over 2 x floor {f['p99']:.4f} + 0.01")
        over = [w for w in test if w.get(key) is not None and w[key] > f["max"]]
        lit_over = [w for w in test if w.get(key + "_off1") is not None and w[key + "_off1"] > f["max"]]
        num[key]["above_floor_max"] = len(over)
        num[key]["above_floor_max_vs_off1_only"] = len(lit_over)
        if key != "mad":
            for w in lit_over:
                over_all.append({"group": name, "stat": label, "id": w["id"], "cls": w["cls"], "floor_max": round(f["max"], 5),
                                 "vs_off1": w.get(key + "_off1"), "vs_off2": w.get(key + "_off2"), "above_both": w in over,
                                 "right_answer": w["answer"], "on_right": w["ok_x"], "off1_right": w["ok_y"],
                                 "off2_right": w.get("ok_off2", w.get("ok_off2_seen")), "on_text": w["text_x"], "off1_text": w["text_y"],
                                 "off2_text": w.get("text_off2"), "d1": [w.get("d1_off1"), w.get("d1_off2")],
                                 "d2": [w.get("d2_off1"), w.get("d2_off2")], "mad": [w.get("mad_off1"), w.get("mad_off2")]})
    # Amended 12-02 00:0xZ (lead 00:00Z), every line against the OFF-1 vs OFF-2 floor:
    # answers: LOST = right in every OFF boot and wrong in ON, GAINED = the reverse; the floor's flips D = requests whose
    # answer differs between the two OFF boots (or the in-boot floor pair); LOST - GAINED <= max(1, D).
    def offs_right(w):
        return [w["ok_y"]] + ([w["ok_off2"]] if "ok_off2" in w else [])
    lost_ans = sum(1 for w in test if not w["ok_x"] and all(offs_right(w)))
    gained = sum(1 for w in test if w["ok_x"] and not any(offs_right(w)))
    d_floor = sum(1 for w in floor if w["ok_x"] != w["ok_y"])
    num.update(answers_lost=lost_ans, answers_gained=gained, answers_floor_flips=d_floor)
    if lost_ans - gained > max(1, d_floor):
        probs.append(f"{name}: answers lost {lost_ans} - gained {gained} = {lost_ans - gained} > max(1, floor flips {d_floor})")
    # pool hit: ON cached under every OFF boot's - 64, against the floor's own OFF-1 vs OFF-2 differences of > 64
    def cached_offs(w):
        return [c for c in (w["cached_y"], w.get("cached_off2")) if c is not None]
    lost = [w["id"] for w in test if w["cached_x"] is not None and cached_offs(w) and w["cached_x"] < min(cached_offs(w)) - 64]
    f_lost = sum(1 for w in floor if w["cached_x"] is not None and w["cached_y"] is not None and abs(w["cached_x"] - w["cached_y"]) > 64)
    num.update(lost_hit=len(lost), floor_hit_diffs=f_lost)
    if len(lost) > f_lost + math.ceil(len(test) / 100):
        probs.append(f"{name}: {len(lost)} requests lost pool hit with the switch on (floor {f_lost}, allowed "
                     f"{f_lost + math.ceil(len(test) / 100)}): {lost[:6]}")
    return probs, num, over_all


def main():
    global CLIENT_DIR, LOGS_GLOB
    ap = argparse.ArgumentParser()
    ap.add_argument("--off1", required=True)
    ap.add_argument("--on", required=True)
    ap.add_argument("--off2")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--switch", choices=("r1", "es", "sr", "none", "idxk4", "idx4emu", "idx4a", "fence"), default="r1",
                    help="r1: ON = early send + stage release; es: ON = early send only (the port's GB300 check); "
                         "sr: ON = stage release only (the R1 bisect boot)")
    ap.add_argument("--emu-ranks", type=int, default=8, help="idx4emu: ranks that must show each site and CHECK (8: one "
                    "PP8 server whose ranks carry both roles)")
    ap.add_argument("--emu-roles", default="", help="idx4emu on the served PD form (ACC-PACK-EMU): per role, the ranks and "
                    "sites that must show ENGAGED and CHECK, e.g. 'prefill=16:init,store,query:store,query;decode=16:init,store:store'; "
                    "replaces --emu-ranks")
    ap.add_argument("--line-stat", choices=("bracket", "off1"), default="bracket", help="the token check's line of record: "
                    "'bracket' = ON's difference to the nearer OFF boot (as 5bb0cc4e); 'off1' = ON against OFF-1 (ACC-PACK-EMU note 2 "
                    "(a)), with the nearer-OFF and ON-vs-OFF-2 numbers printed beside, not lines")
    ap.add_argument("--ref-floor", default="", help="a result.json whose OFF/OFF floor is printed beside this claim's floor on "
                    "every tail line, report only (ACC-PACK-EMU note 2 (c): R1A's, r1a_floor_b851a055.json)")
    ap.add_argument("--emu-layers", default="", help="idx4emu counter tree: the DSA layers the K31_IDX4EMU_COUNT lines must "
                    "cover (comma list); empty = a tree without counters, per-layer engagement 'not measured'")
    ap.add_argument("--emu-pp-partition", default="", help="idx4emu counter tree: the prefill's layers per PP stage, as the "
                    "boot's SGLANG_PP_LAYER_PARTITION (e.g. 11,12,12,12,12,12,12,10): rank tag PPk must count exactly the DSA "
                    "layers of stage k")
    ap.add_argument("--emu-q-heads", type=int, default=32, help="index query heads per row (the query-moved share; note (d))")
    ap.add_argument("--emu-key-dim", type=int, default=128, help="key values per stored index row (the keys-moved share)")
    ap.add_argument("--idx4a-roles", default="", help="idx4a: per role, the ranks and sites that must show K31_IDXFP4A ENGAGED "
                    "and CHECK, e.g. 'prefill=16:init,store,topk:store;decode=16:init,store:'")
    ap.add_argument("--idx4a-pp-partition", default="", help="idx4a: the prefill's layers per PP stage (the boot's "
                    "SGLANG_PP_LAYER_PARTITION); stage k's pool must hold 776 B (ON) or 708 B (OFF) x its DSA layers per token")
    ap.add_argument("--idx4a-dsa-layers", default="3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63,67,71,75,79,83,87,91,92",
                    help="idx4a: K3.1's DSA layers")
    ap.add_argument("--client-dir", default=CLIENT_DIR, help="the client's records under each logs dir")
    ap.add_argument("--logs-glob", default="", help="a rig server's logs under each logs dir (e.g. 'server-*.log'): read as "
                    "one role 'agg' in place of *_prefill_w*.out / *_decode_w*.out (IDXFP4-BUILD SCREEN-A)")
    ap.add_argument("--fence-all", action="store_true", help="the tree carries the fence ON in every boot (R1 on A5BF, ledger "
                    "'ACC-R1 RE-REGISTERED on the fenced tree'): every boot must show 'PP PD fence' fenced_segments > 0 on all "
                    "8 stages, else VOID")
    ap.add_argument("--no-pool", default="", help="boots without an Atrium pool (comma list of off1,on,off2)")
    a = ap.parse_args()
    CLIENT_DIR, LOGS_GLOB = a.client_dir, a.logs_glob
    es, sr = a.switch == "es", a.switch == "sr"
    if es or sr:
        a.switch = "r1"  # the r1 checks of the switch that is on (es: early send only; sr: stage release only)
    no_pool = {x for x in a.no_pool.split(",") if x}
    meta = {p["id"]: p for p in json.load(open(a.meta))["list"]}
    boots = {"off1": load_boot(a.off1), "on": load_boot(a.on)}
    if a.off2:
        boots["off2"] = load_boot(a.off2)
    three = "off2" in boots
    problems, outliers, table, notes, void = [], [], {}, [], []
    # validity lines per boot: {(check, pass or key): set of request ids or {True}}; classified after the loop
    vfail = {t: {} for t in boots}
    for tag, b in boots.items():
        if b["no_logprobs"]:
            void.append(f"{tag}: the frontend returned no logprobs (eval_pre/tok/NO_LOGPROBS.json)")
        if not b["done"] or b["done"].get("rc") != 0:
            void.append(f"{tag}: the client did not finish (DONE.json: {(b['done'] or {}).get('rc')})")
        for name, recs in b["passes"].items():
            errs = {r["id"] for r in recs if r.get("error")}
            if errs:
                vfail[tag][("failed requests", name)] = errs
            if name in REHIT:
                low = {r["id"] for r in recs if not r.get("error") and (r.get("cached_tokens") or 0) < (r.get("prompt_tokens") or 0) - 128}
                if low:
                    vfail[tag][("re-hit cached tokens under prompt - 128", name)] = low
            if name in POOL_PASSES and tag not in no_pool:  # the prefix came from the arenas (the stage-0 line of each request)
                ok = n = 0
                for r in recs:
                    if r.get("error") or r["cls"].endswith("w") and not r.get("pool"):
                        continue
                    n += 1
                    p = meta.get(r["id"], {})
                    want = (p.get("prefix_tokens", 0) if name in ("T2", "T3") else
                            (p.get("new_tokens", 0) if (name.startswith("TT") and r["cls"] == "T3") else p.get("tokens", 0))) // 64
                    q = r.get("pool")
                    ok += bool(q and q["state"] == 1 and q["host_pages"] + q["gpu_pages"] >= 0.9 * want and q["host_pages"] > 0)
                share = round(100 * ok / max(1, n), 1)
                table.setdefault("pool_loads_pct", {}).setdefault(tag, {})[name] = share
                if share < 90:
                    vfail[tag][("pool loads under 90 % of the pass (the pass did not test the pool as designed)", name)] = {True}
        for w, n in {**b["bad"], **{"decode: " + k: v for k, v in b["bad_decode"].items()}}.items():
            vfail[tag][("bad log line", w)] = {True}
        for k in (b["service"] or {}):
            vfail[tag][("service fault counter not zero", k)] = {True}
        for k, v in b["idle"].items():
            if v["holding_deferred_frees"]:
                vfail[tag][("holding deferred frees not 0 at the last idle line", f"stage {k}")] = {True}
        if b["idle"] and len({(v["used"], v["available"], v["mamba_used"]) for v in b["idle"].values()}) > 1:
            notes.append(f"{tag}: the stages' last idle pool lines differ (they are printed at different times): "
                         f"{ {k: (v['at'], v['used'], v['available'], v['mamba_used']) for k, v in sorted(b['idle'].items())} }")
        cw = {k: {x: v for x, v in s.items() if "wait" in x} for k, s in sorted(b["stage_stats"].items())}
        table.setdefault("stage_waits", {})[tag] = cw
        if a.switch == "r1" and not sr and tag == "on" and any(s.get("cpu_waits") for s in b["stage_stats"].values()):
            problems.append(f"on: a stage fell back to CPU waits: {cw}: the ON boot does not count")
        if a.switch == "r1" and not sr and tag == "on" and b["stage_stats"] and not all(s.get("gpu_waits") for s in b["stage_stats"].values()):
            problems.append(f"on: gpu_waits is not above 0 on every stage: {cw}")
    # Amended rule (lead 12-02 00:00Z): a validity line that also fails in an OFF boot (same request, or same pass / key) is
    # a setup line, reported apart and not counted; one that fails in ON only is a problem.
    setup = []
    offs = [t for t in boots if t != "on"]
    for t in offs:
        for (check, where), ids in vfail[t].items():
            setup.append(f"{t} {where}: {check}" + ("" if ids == {True} else f": {sorted(ids)[:6]}"))
    for (check, where), ids in vfail["on"].items():
        seen = set().union(*[vfail[t].get((check, where), set()) for t in offs]) if offs else set()
        own = ids - seen if ids != {True} else (set() if True in seen else {True})
        if own:
            problems.append(f"on {where}: {check}" + ("" if own == {True} else f": {len(own)} requests {sorted(own)[:6]}"))
        if ids - own:
            setup.append(f"on {where}: {check} (also in an OFF boot)" + ("" if ids == {True} else f": {sorted(ids - own)[:6]}"))
    table["setup_lines"] = setup
    table["void"] = void
    # the switch did what it says
    on, sent = boots["on"], sum(len(v) for v in boots["on"]["passes"].values())
    table["early_send"] = {t: {"loop_start_line_stages": sorted(b["early_on"]), "count_lines": {k: v[:2] for k, v in sorted(b["early_n"].items())}}
                           for t, b in boots.items()}
    table["stage_release"] = {t: b["stage_rel"] for t, b in boots.items()}
    if a.switch == "r1":  # ON = early send + stage release (R1); OFF = neither
        if not sr and sorted(on["early_on"]) != list(range(8)):
            problems.append(f"on: the early-send loop-start line is not on all 8 stages: {sorted(on['early_on'])}")
        if sr and (on["early_on"] or on["early_n"]):
            problems.append(f"on: early-send lines in a stage-release-only boot: {sorted(on['early_on'])}")
        if not es and sorted(on["stage_rel"]) != list(range(8)):
            problems.append(f"on: the stage-release line is not on all 8 stages: {sorted(on['stage_rel'])}")
        if not es and not (on["stage_rel"].get(0) or {}).get("early"):
            problems.append(f"on: PP0's stage-release 'early' is 0: the switch did not release early ({on['stage_rel'].get(0)})")
        sr_bad = {k: {x: v[x] for x in ("wait_timeouts", "late_failed") if v.get(x)} for k, v in on["stage_rel"].items()
                  if v.get("wait_timeouts") or v.get("late_failed")}
        if sr_bad:
            problems.append(f"on: stage release timed out or failed late: {sr_bad}")
    for t in ("off1", "off2"):
        if a.switch == "r1" and t in boots and (boots[t]["early_on"] or boots[t]["early_n"] or boots[t]["stage_rel"]):
            problems.append(f"{t}: early-send or stage-release lines in an OFF boot: {sorted(boots[t]['early_on'])}, "
                            f"{sorted(boots[t]['stage_rel'])}")
    if a.switch == "fence":  # ON = SGLANG_PP_PD_FENCE_TRANSFER_READS=1 (k31-pp-tail 982d7b8760); OFF = unset
        table["fence"] = {t: {"engaged_stages": sorted(b["fence_on"]), "counters": b["fence_n"]} for t, b in boots.items()}
        if sorted(on["fence_on"]) != list(range(8)):
            problems.append(f"on: the fence engagement line is not on all 8 stages: {sorted(on['fence_on'])}")
        if not on["fence_n"] or not all((v.get("fenced_segments") or 0) > 0 for v in on["fence_n"].values()):
            problems.append(f"on: 'PP PD fence' fenced_segments not > 0 on every stage: {on['fence_n']}")
        for t in ("off1", "off2"):
            if t in boots and (boots[t]["fence_on"] or boots[t]["fence_n"]):
                problems.append(f"{t}: fence lines in an OFF boot: {sorted(boots[t]['fence_on'])}")
    table["abort_lines"] = {t: b.get("abort_lines") or {} for t, b in boots.items()}
    for t, b in boots.items():  # in any boot: a fence drain timeout or a transfer timeout is a data-path failure
        if b.get("abort_lines"):
            problems.append(f"{t}: data-path abort lines in the prefill log: {b['abort_lines']}")
    if a.fence_all:  # the fence is not the switch under test: it must be engaged in every boot, OFF included
        table["fence_all"] = {t: {"stages": sorted(b["fence_n"]), "fenced_segments": {k: v.get("fenced_segments") for k, v in b["fence_n"].items()}}
                              for t, b in boots.items()}
        for t, b in boots.items():
            if sorted(b["fence_n"]) != list(range(8)) or not all((v.get("fenced_segments") or 0) > 0 for v in b["fence_n"].values()):
                void.append(f"{t}: the fence proof is missing ('PP PD fence' fenced_segments > 0 on all 8 stages): "
                            f"{table['fence_all'][t]['fenced_segments']}")
    if a.switch == "idxk4":  # IDXK4-GATE.md: ON = K31_IDXK4 on prefill and decode; OFF = neither
        table["idxk4"] = {t: b["idxk4"] for t, b in boots.items()}
        x = on["idxk4"]
        for site in ("pool", "store", "query", "logits"):
            if x["decode"].get(site, 0) < 16:
                problems.append(f"on: K31_IDXK4 ENGAGED site={site} on {x['decode'].get(site, 0)} decode ranks, want 16")
        if x["prefill"].get("store", 0) < 8:
            problems.append(f"on: K31_IDXK4 ENGAGED site=store on {x['prefill'].get('store', 0)} prefill ranks, want every stage (>= 8)")
        badc = [c for c in x["check"] if c["bad"] or not c["bitwise"] or not c["stride_eq"]]
        if not x["check"]:
            problems.append("on: no K31_IDXK4 CHECK line (K31_IDXK4_CHECK=8 on decode)")
        elif badc:
            problems.append(f"on: K31_IDXK4 CHECK not bitwise on {len(badc)} of {len(x['check'])} calls: {badc[:3]}")
        for t in ("off1", "off2"):
            if t in boots and (boots[t]["idxk4"]["decode"] or boots[t]["idxk4"]["prefill"]):
                problems.append(f"{t}: K31_IDXK4 ENGAGED lines in an OFF boot: {boots[t]['idxk4']}")
        if x["declines"]:
            notes.append(f"on: K31_IDXK4 declines (the DeepGEMM FP4 fallback is the same math): {x['declines']}")
    if a.switch == "idx4emu":  # ledger IDXFP4-BUILD SCREEN-A: ON = SGLANG_K31_IDX4EMU=A on every rank; OFF = unset
        # (the row: "Engagement, else VOID": every line of this block makes the screen VOID, never FAIL)
        table["idx4emu"] = {t: b["idx4emu"] for t, b in boots.items()}
        x = on["idx4emu"]
        need = {}  # (role or None, site) -> ranks, for ENGAGED ('e') and CHECK ('c')
        if a.emu_roles:
            for spec in a.emu_roles.split(";"):
                role, rest = spec.split("=")
                n, es, cs = rest.split(":")
                need.update({("e", role, s): int(n) for s in es.split(",") if s})
                need.update({("c", role, s): int(n) for s in cs.split(",") if s})
        else:
            need.update({("e", None, s): a.emu_ranks for s in ("init", "store", "query")})
            need.update({("c", None, s): a.emu_ranks for s in ("store", "query")})
        for (kind, role, site), n in need.items():
            if kind != "e":
                continue
            got = x["eng"].get(site, 0) if role is None else x["eng_by_role"].get(f"{role}/{site}", 0)
            if got < n:
                void.append(f"on: K31_IDX4EMU ENGAGED site={site}{'' if role is None else ' role=' + role} on {got} ranks, want {n}")
        if x["forms"] != ["A"]:
            void.append(f"on: K31_IDX4EMU form {x['forms']}, want ['A']")
        if x["untagged"]:
            void.append(f"on: K31_IDX4EMU lines without a rank tag: {x['untagged']} (ranks cannot be counted)")
        for (kind, role, site), n in need.items():  # once per rank and site, outside graph capture; bitwise over > 0 rows
            if kind != "c":
                continue
            cs = [c for c in x["check"] if c["site"] == site and (role is None or c["role"] == role)]
            if len({c["rank"] for c in cs}) < n:
                void.append(f"on: K31_IDX4EMU_CHECK site={site}{'' if role is None else ' role=' + role} on "
                            f"{len({c['rank'] for c in cs})} ranks, want {n}")
        badc = [c for c in x["check"] if c["mismatches"] or not c["bitwise"] or c["rows"] <= 0]
        for site in sorted({c["site"] for c in badc}):
            cs = [c for c in x["check"] if c["site"] == site]
            bs = [c for c in badc if c["site"] == site]
            void.append(f"on: K31_IDX4EMU_CHECK site={site} not bitwise or 0 rows on {len(bs)} of {len(cs)} lines: {bs[:3]}")
        # per-layer, per-call counters (ACC-PACK-EMU note 2 (d)): every rank's last K31_IDX4EMU_COUNT line; a prefill
        # worker's PP stages together cover every DSA layer once, a decode rank covers all; on a rank, the calls of its
        # layers differ by at most 1 (a read-out may land inside a forward), rows and keys moved > 0 on every layer
        cnt, csum = x.get("count") or {}, {}
        want = sorted(int(v) for v in a.emu_layers.split(",")) if a.emu_layers else []
        own = {}  # PP stage -> its DSA layers, from the boot's partition
        if a.emu_pp_partition:
            lo = 0
            for k, c in enumerate(int(v) for v in a.emu_pp_partition.split(",")):
                own[k] = [L for L in want if lo <= L < lo + c]
                lo += c
        roles_need = {}
        for (kind, role, site), n in need.items():
            if kind == "e" and role is not None:
                roles_need.setdefault(role, [n, False])
                roles_need[role][1] |= site == "query"
        for role in sorted(set(roles_need) | {v["role"] for v in cnt.values()}):
            n, need_q = roles_need.get(role, [0, False])
            rks = {k: v for k, v in sorted(cnt.items()) if v["role"] == role}
            bad, cover = [], {}
            tot = [0] * 6
            for k, v in rks.items():
                act = {L: c for L, c in v["layers"].items() if c[0] > 0}
                for L, c in act.items():
                    cover.setdefault(v["worker"], {}).setdefault(L, []).append(k)
                    tot = [p + q for p, q in zip(tot, c)]
                pp = re.search(r"PP(\d+)", v.get("tag") or "")
                exp = want if role != "prefill" else (own.get(int(pp[1])) if own and pp else None)
                if role == "prefill" and own and exp is None:
                    bad.append(f"{k}: no PP stage in the rank tag {v.get('tag')!r}, so its layers cannot be checked")
                if exp is not None and sorted(act) != exp:
                    bad.append(f"{k}: store calls on {len(act)} layers, missing {sorted(set(exp) - set(act))[:6]}, "
                               f"outside {sorted(set(act) - set(exp))[:6]}")
                sc = [c[0] for c in act.values()]
                if sc and max(sc) - min(sc) > 1:
                    bad.append(f"{k}: store calls differ across its layers, {min(sc)}..{max(sc)}")
                zero = [L for L, c in act.items() if c[1] <= 0 or c[2] <= 0]
                if zero:
                    bad.append(f"{k}: store rows or keys moved 0 on layers {zero[:6]}")
                if need_q:
                    qc = [c[3] for c in act.values()]
                    if qc and (min(qc) < 1 or max(qc) - min(qc) > 1):
                        bad.append(f"{k}: query calls {min(qc)}..{max(qc)} across its layers")
                    qz = [L for L, c in act.items() if c[5] <= 0]
                    if qz:
                        bad.append(f"{k}: query values moved 0 on layers {qz[:6]}")
                else:  # decode, verify and draft-extend keep FP8 queries (note (d)): no query call on any layer
                    qn = [L for L, c in v["layers"].items() if c[3] > 0]
                    if qn:
                        bad.append(f"{k}: query calls on layers {qn[:6]}, want none in role {role}")
            if role == "prefill":
                for wk, lay in sorted(cover.items()):
                    dup = {L: r for L, r in lay.items() if len(r) > 1}
                    if sorted(lay) != want or dup:
                        bad.append(f"prefill worker {wk}: layers missing {sorted(set(want) - set(lay))[:6]}, outside "
                                   f"{sorted(set(lay) - set(want))[:6]}, on two ranks {sorted(dup)[:6]}")
                if want and not cover:
                    bad.append("prefill: no worker with counted layers")
            lags = {}  # the rank's last COUNT tick against the last forward line of its log (same clock, same file)
            for k, v in rks.items():
                lf = x.get("last_fwd", {}).get(v["file"])
                if v.get("ts") and lf and lf > v["ts"]:
                    lags[k] = (time.mktime(time.strptime(lf, "%Y-%m-%d %H:%M:%S"))
                               - time.mktime(time.strptime(v["ts"], "%Y-%m-%d %H:%M:%S")))
            csum[role] = {"lag": ("complete: every rank's last tick is at or after the last forward line of its log" if not lags
                                  else f"LAGS on {len(lags)} ranks, up to {max(lags.values()):.0f} s: totals miss the forwards after "
                                       "the last tick"), "lag_s_by_rank": lags,
                          "ranks": len(rks), "want_ranks": n, "store_calls": tot[0], "store_rows": tot[1], "keys_moved": tot[2],
                          "keys_moved_share": round(tot[2] / (tot[1] * a.emu_key_dim), 6) if tot[1] else None,
                          "query_calls": tot[3], "query_rows": tot[4], "query_values_moved": tot[5],
                          "query_moved_share": round(tot[5] / (tot[4] * a.emu_q_heads * a.emu_key_dim), 6) if tot[4] else None,
                          "store_calls_by_rank": {k: [min((c[0] for c in v["layers"].values() if c[0] > 0), default=0),
                                                      max((c[0] for c in v["layers"].values()), default=0)] for k, v in rks.items()},
                          "problems": bad}
            if want and role in roles_need:
                if len(rks) < n:
                    void.append(f"on: K31_IDX4EMU_COUNT role={role} on {len(rks)} ranks, want {n}")
                if bad:
                    void.append(f"on: K31_IDX4EMU_COUNT role={role}: {len(bad)} problems: {bad[:3]}")
        table["idx4emu_counts"] = {"layers_wanted": want, "by_role": csum}
        if not want:
            notes.append("per-layer engagement (ACC-PACK-EMU note 2 (d)): NOT MEASURED - the tree has no counters; reviewer's "
                         "limit: ENGAGED and CHECK print once per site per rank on one layer, so nothing shows that every DSA layer "
                         "and every call took the snap path" + (" (COUNT lines seen, reported, not required)" if cnt else ""))
        for t in ("off1", "off2"):
            if t in boots and (boots[t]["idx4emu"]["eng"] or boots[t]["idx4emu"]["check"] or boots[t]["idx4emu"].get("count")):
                void.append(f"{t}: K31_IDX4EMU lines in an OFF boot: {boots[t]['idx4emu']}")
    if a.switch == "idx4a":  # ACC-PACK-EMU on the real form-A tree: ON = SGLANG_K31_IDXFP4A=A on prefill and decode, OFF =
        # the same tree with it unset. Every line of this block makes the run VOID, never FAIL (row line (1)).
        x = on["idx4a"]
        table["idx4a"] = {t: {k: v for k, v in b["idx4a"].items() if k != "pack"} for t, b in boots.items()}
        need = {}  # (kind, role, site) -> ranks; kind 'e' = ENGAGED, 'c' = CHECK
        for spec in (s for s in a.idx4a_roles.split(";") if s):
            role, rest = spec.split("=")
            n, es_, cs_ = rest.split(":")
            need.update({("e", role, s): int(n) for s in es_.split(",") if s})
            need.update({("c", role, s): int(n) for s in cs_.split(",") if s})
        if not need:
            void.append("idx4a: no --idx4a-roles (the ranks and sites that must engage)")
        for (kind, role, site), n in need.items():
            if kind == "e":
                got = x["eng_by_role"].get(f"{role}/{site}", 0)
                if got < n:
                    void.append(f"on: K31_IDXFP4A ENGAGED site={site} role={role} on {got} ranks, want {n}")
            else:
                got = len({c["rank"] for c in x["check"] if c["site"] == site and c["role"] == role})
                if got < n:
                    void.append(f"on: K31_IDXFP4A_CHECK site={site} role={role} on {got} ranks, want {n}")
        if x["untagged"]:
            void.append(f"on: K31_IDXFP4A lines without a rank tag: {x['untagged']} (ranks cannot be counted)")
        det = x["detail"]
        forms = sorted({str(d.get("form")) for k, v in det.items() if k.endswith("/init") for d in v.values()})
        if forms != ["A"]:
            void.append(f"on: K31_IDXFP4A init form {forms}, want ['A']")
        nok4 = [(rk, d) for k, v in det.items() if k.endswith("/store") for rk, d in v.items()
                if d.get("role") == "P" and d.get("k4") != "1"]
        if nok4:
            void.append(f"on: K31_IDXFP4A store role=P without k4=1 on {len(nok4)} ranks: {nok4[:3]}")
        # the D holds no planes (kv_cache_configurator.py:152-167): its store line is role=D k4=0; a prefill rank prints role=P
        wrong = [(k, rk, d.get("role"), d.get("k4")) for k, v in det.items() if k.endswith("/store") for rk, d in v.items()
                 if (k.startswith("decode/") and (d.get("role"), d.get("k4")) != ("D", "0"))
                 or (k.startswith("prefill/") and d.get("role") != "P")]
        if wrong:
            void.append(f"on: K31_IDXFP4A store line with the wrong role or k4 on {len(wrong)} ranks: {wrong[:3]}")
        dsite = sorted(k for k in x["eng_by_role"] if k.startswith("decode/") and k not in ("decode/init", "decode/store"))
        dpack = sorted(rk for rk, ls in x["pack"].items() if any(l.get("role") == "decode" for l in ls))
        if dsite or dpack:
            void.append(f"on: decode prints form-A lines it has no path for: sites {dsite}, PACK on {len(dpack)} ranks {dpack[:3]}")
        low = [(rk, d.get("chunk_rows")) for k, v in det.items() if k.endswith("/topk") for rk, d in v.items()
               if float(d.get("chunk_rows") or 0) < 64]
        if low:
            void.append(f"on: K31_IDXFP4A topk chunk_rows under 64 on {len(low)} ranks: {low[:3]}")
        # a CHECK is bitwise, or its 132 B mismatches are exactly its inexact rows (counted; kern-fuse 06:26Z); 68 B rows never differ
        pchk = [c for c in x["check"] if c["role"] == "prefill"]
        badc = [c for c in pchk if c["rows"] <= 0 or c["mm68"] != 0 or c["bitwise"] != 1]
        if badc:
            void.append(f"on: K31_IDXFP4A_CHECK failing on {len(badc)} of {len(pchk)} prefill lines (bitwise=1, rows > 0 and "
                        f"mismatches68=0 required; inexact rows are not accepted in place of bitwise): {badc[:3]}")
        inexact = sum(c["inexact"] for c in pchk)
        if inexact:
            notes.append(f"on: K31_IDXFP4A_CHECK inexact rows on prefill: {inexact} over {len(pchk)} lines (VOID above)")
        dchk = [c for c in x["check"] if c["role"] == "decode"]
        if dchk:  # printed only on an eager store; not required, not judged (idx-fp4b 11:00Z)
            vals = sorted({(c["mm132"], c["mm68"], c["inexact"], c["bitwise"]) for c in dchk})
            notes.append(f"on: decode K31_IDXFP4A_CHECK lines (reported, not judged): {len(dchk)} lines on "
                         f"{len({c['rank'] for c in dchk})} ranks; (mismatches132, mismatches68, inexact_rows, bitwise) {vals[:4]}")
        if x["bad"]:
            void.append(f"on: '{A4_BAD}' printed {x['bad']} times (risk (h))")
        # risk (g), the pack after Atrium host loads: every PACK line fail-closed clean (refused_rows 0, incomplete_batches 0);
        # on a rank's last line, if it is later than its log's last forward line (a quiet tick), packed_pages == expected_packed
        # and list_pages + cancelled_pages == loaded_pages (loaded_pages -1: the linker keeps none, not read)
        want_pk = sum(n for (kind, role, site), n in need.items() if kind == "e" and role == "prefill" and site == "init")
        packed, quiet, pk_bad = 0, 0, []
        for rk, ls in sorted(x["pack"].items()):
            pk_bad += [(rk, l) for l in ls if int(l.get("refused_rows", 0)) or int(l.get("incomplete_batches", 0))]
            last, lf = ls[-1], boots["on"]["idx4emu"]["last_fwd"].get(rk.split("/")[0])
            packed += int(last.get("packed_pages", 0))
            if last.get("ts") and lf and last["ts"] > lf:
                quiet += 1
                lp = int(last.get("loaded_pages", -1))
                if int(last.get("packed_pages", 0)) != int(last.get("expected_packed", 0)) or (
                        lp >= 0 and int(last.get("list_pages", 0)) + int(last.get("cancelled_pages", 0)) != lp):
                    pk_bad.append((rk, last))
        if pk_bad:
            void.append(f"on: K31_IDXFP4A PACK lines not met on {len(pk_bad)} lines: {pk_bad[:3]}")
        notes.append(f"on: K31_IDXFP4A PACK lines on {len(x['pack'])} of {want_pk} prefill ranks (a rank prints them only after "
                     f"its first host load, index_key_cache.py:166-170)")
        table["idx4a_pack"] = {"ranks": len(x["pack"]), "quiet_last_ticks": quiet, "packed_pages_last_sum": packed}
        notes.append(f"risk (g), the pack after Atrium host loads: packed_pages summed over each rank's last PACK line = {packed} "
                     + ("(EXERCISED)" if packed else "(NOT EXERCISED: no loaded page was packed, so this verdict does not cover (g))")
                     + f"; quiet last ticks read on {quiet} of {len(x['pack'])} ranks")
        # the planes in the prefill pool: stage k holds 776 B (ON) or 708 B (OFF) x its DSA layers per token, within 0.5 %
        if a.idx4a_pp_partition:
            dsa, own, lo = [int(v) for v in a.idx4a_dsa_layers.split(",")], [], 0
            for c in (int(v) for v in a.idx4a_pp_partition.split(",")):
                own.append(sum(lo <= L < lo + c for L in dsa))
                lo += c
            pool = {}
            for t, b in boots.items():
                per = 776 if t == "on" else 708
                for rk, kv in b["idx4a"]["kv"].items():
                    if kv["role"] != "prefill":
                        continue
                    st = re.search(r"PP(\d+)", rk.split("/", 1)[1])
                    if not st or int(st[1]) >= len(own):
                        void.append(f"{t}: prefill KV line without a known PP stage: {rk}")
                        continue
                    bpt, want = kv["gb"] * 2 ** 30 / kv["tokens"], per * own[int(st[1])]
                    if abs(bpt - want) > 0.005 * want:
                        void.append(f"{t}: {rk} KV {bpt:.1f} B per token, want {per} x {own[int(st[1])]} = {want} (+-0.5 %)")
                    pool.setdefault(t, {})[rk] = kv["tokens"]
                if len(pool.get(t, {})) < want_pk:
                    void.append(f"{t}: prefill KV lines on {len(pool.get(t, {}))} ranks, want {want_pk}")
            table["idx4a_pool"] = pool
            if pool.get("on") and pool.get("off1"):
                r = sum(pool["on"].values()) / sum(pool["off1"].values())
                notes.append(f"stated OFF / ON difference: ON's prefill pool holds x{r:.4f} OFF-1's tokens (planes: 776 against 708 "
                             f"B per DSA layer; expected about x0.912)")
        else:
            void.append("idx4a: no --idx4a-pp-partition (the planes-in-pool line cannot be read)")
        # the D's pool: 708 B x all DSA layers per token in OFF and ON alike; 776 on a D means the role logic misfired
        nd = len(a.idx4a_dsa_layers.split(","))
        for t, b in boots.items():
            dk = {rk: kv for rk, kv in b["idx4a"]["kv"].items() if kv["role"] == "decode"}
            if not dk:
                void.append(f"{t}: no decode KV line (the D pool cannot be read)")
            for rk, kv in dk.items():
                bpt = kv["gb"] * 2 ** 30 / kv["tokens"]
                if abs(bpt - 708 * nd) > 0.005 * 708 * nd:
                    void.append(f"{t}: decode {rk} KV {bpt:.1f} B per token, want 708 x {nd} = {708 * nd} (+-0.5 %)")
            table.setdefault("idx4a_decode_kv", {})[t] = len(dk)
            if b["idx4a"]["fb"]:
                void.append(f"{t}: '{A4_FALLBACK}' printed {b['idx4a']['fb']} times (the boot ran the unfused top-k)")
        for t in ("off1", "off2"):
            if t in boots and (boots[t]["idx4a"]["eng_by_role"] or boots[t]["idx4a"]["check"] or boots[t]["idx4a"]["pack"]):
                void.append(f"{t}: K31_IDXFP4A lines in an OFF boot: {boots[t]['idx4a']['eng_by_role']}")
    if LOGS_GLOB and {"off1", "on", "off2"} & set(boots) <= no_pool:
        notes.append("rig server without Atrium arenas (--logs-glob, --no-pool on every boot): the group 'first executions on a pool prefix (T2, T3)' holds T2 and T3 as sent here, with no pool prefix")
    if a.switch != "r1" or sr:
        pass
    elif not on["early_n"]:
        notes.append(f"on: no early-send count line (it prints every 4,096 sends; the client sent {sent} requests)")
    else:
        if len({v[0] for v in on["early_n"].values()}) > 1 or sorted(on["early_n"]) != list(range(8)):
            problems.append(f"on: the early-send count differs between stages: {on['early_n']}")
        if any(v[1] for v in on["early_n"].values()):
            problems.append(f"on: results waited is not 0: {on['early_n']}")
    for tag, b in boots.items():  # PAD: tiny prompts, no logprobs; all must answer, and answer right
        pad = next((x for x in ((b["done"] or {}).get("passes") or []) if x.get("pass") == "PAD"), None)
        table.setdefault("pad", {})[tag] = pad
        if pad and (pad["errors"] or pad["answers_right"] < pad["n"] - max(1, pad["n"] // 200)):
            line = f"{tag} PAD: {pad['errors']} failed and {pad['n'] - pad['answers_right']} wrong of {pad['n']} tiny requests"
            off_bad = any((((boots[t]["done"] or {}).get("passes") or []) and any(
                x.get("pass") == "PAD" and (x["errors"] or x["answers_right"] < x["n"] - max(1, x["n"] // 200))
                for x in (boots[t]["done"] or {}).get("passes") or [])) for t in boots if t != "on")
            if tag != "on" or off_bad:
                table.setdefault("setup_lines", []).append(line + (" (also in an OFF boot)" if tag == "on" else ""))
            else:
                problems.append(line)
    # the comparisons: per pass the plain pairs (a table), per group the rule
    names = [n for n in ("T1", "L", "T2", "L.r1", "T3", "L.c", "TT.r1") if n in on["passes"]]
    prs = {}
    for name in names:
        prs[name] = {"t1": pair(on["passes"][name], boots["off1"]["passes"].get(name, []))}
        if three:
            prs[name]["t2"] = pair(on["passes"][name], boots["off2"]["passes"].get(name, []))
            prs[name]["floor"] = pair(boots["off1"]["passes"].get(name, []), boots["off2"]["passes"].get(name, []))
            floor_name = "OFF-1 against OFF-2"
        elif name in ("L.r1", "TT.r1") and name[:-1] + "2" in boots["off1"]["passes"]:
            prs[name]["floor"] = pair(boots["off1"]["passes"][name[:-1] + "2"], boots["off1"]["passes"][name])
            floor_name = "OFF-1's second run against its first"
        elif name in ("T1", "T2", "T3"):  # the twins against their base chains, in OFF-1
            base = [r for r in boots["off1"]["passes"][name] if not r["cls"].endswith("w")]
            tw = [dict(r, id="c" + r["id"][1:]) for r in boots["off1"]["passes"][name] if r["cls"].endswith("w")]
            prs[name]["floor"] = pair(tw, base)
            floor_name = "twin chains against their base chains in OFF-1 (an upper bound of the noise)"
        else:
            prs[name]["floor"] = {"n": 0, "rows": []}
            floor_name = "none in the two-boot plan"
        table[name] = {"floor_is": floor_name, "test_on_vs_off1": {k: v for k, v in prs[name]["t1"].items() if k != "rows"},
                       "floor": {k: v for k, v in prs[name]["floor"].items() if k != "rows"},
                       **({"on_vs_off2": {k: v for k, v in prs[name]["t2"].items() if k != "rows"}} if three else {})}
    groups, pooled_test, pooled_floor = {}, [], []
    for gname, members in GROUPS:
        members = [m for m in members if m in prs]
        if not members:
            continue
        rows_b = [w for m in members for w in bracket(prs[m]["t1"]["rows"], prs[m]["t2"]["rows"] if three else None)]
        test = literal(rows_b, "off1") if three and a.line_stat == "off1" else rows_b
        floor = [w for m in members for w in prs[m]["floor"]["rows"]]
        if not floor:
            notes.append(f"{gname}: no floor in this plan; numbers only")
            groups[gname] = {"n": len(test)}
            continue
        p, num, over = judge(test, floor, gname)
        if test is not rows_b:  # report only, never lines (ACC-PACK-EMU note 2 (a))
            num["beside"] = {"nearer_off": judge(rows_b, floor, gname)[1], "on_vs_off2": judge(literal(rows_b, "off2"), floor, gname)[1]}
        problems += p
        outliers += over
        groups[gname] = num
        pooled_test += test
        pooled_floor += floor
    table["groups"] = groups
    # report only: answers lost / gained against OFF-1 by the needle's zone (first / edge / middle / end; pp-tail W3 predicts
    # middle-chunk rows), per pass
    zones = {}
    for name in names:
        for w in prs[name]["t1"]["rows"]:
            z = (meta.get(w["id"]) or {}).get("zone", "?")
            c = zones.setdefault(name, {}).setdefault(z, {"n": 0, "lost": 0, "gained": 0})
            c["n"] += 1
            c["lost"] += int(w["ok_y"] and not w["ok_x"])
            c["gained"] += int(w["ok_x"] and not w["ok_y"])
    table["answers_by_zone"] = zones
    # the count above the floor's maximum, once over every compared request (1 in 100 allowed, as 2 of 200)
    allowed = max(1, math.ceil(len(pooled_test) / 100))
    both_offs = three and a.line_stat == "bracket"  # off1: a request counts against OFF-1 alone
    counts = {}
    for key, label in (("d1", "first-token"), ("d2", "second-token")):
        fmax = {g: (groups[g].get(key) or {}).get("floor", {}).get("max") for g in groups}
        both = [o for o in outliers if o["stat"] == label and o["above_both"]]
        lit = [o for o in outliers if o["stat"] == label]
        counts[label] = {"above_floor_max_of_its_group": len(both), "vs_off1_only": len(lit), "allowed": allowed,
                         "of": len(pooled_test), "floor_max_by_group": fmax}
        if len(both) > allowed:
            probs_ = (f"{len(both)} requests with a {label} logprob difference above the floor's maximum of their group"
                      + (" against both OFF boots" if both_offs else " against OFF-1" if three else "")
                      + f" (allowed {allowed} of {len(pooled_test)})")
            problems.append(probs_)
        if any(o["off1_right"] and (not both_offs or o.get("off2_right")) and not o["on_right"] for o in both):  # (amended rule:
            # judged against the floor, so only an answer right in every OFF boot counts as turned wrong; k31-state-tier 04:3xZ)
            problems.append(f"a request above the floor's {label} maximum turned a right answer wrong")
    table["above_floor_max"] = counts
    # every tail line with the order statistic that sets its p99 and a second OFF/OFF floor beside it (note 2 (c), report only)
    ref, tails = {}, []
    if a.ref_floor:
        rj = json.load(open(a.ref_floor))
        ref = (rj.get("table") or {}).get("groups") or {}
        table["ref_floor"] = {"file": a.ref_floor, "verdict": rj.get("verdict"), "three_boots": rj.get("three_boots")}

    def p99s(d):
        return f"{d['p99']:.4f} ({kth(d['n'])}{'st' if kth(d['n']) == 1 else 'nd' if kth(d['n']) == 2 else 'th'} largest of {d['n']})"
    for g, num in groups.items():
        if not num.get("d1"):
            continue
        rg = ref.get(g) or {}
        num["ref_floor_identical_pct"], num["ref_floor_tail_identical_pct"] = rg.get("floor_identical_pct"), rg.get("floor_tail_identical_pct")
        for key in ("d1", "d2", "mad"):
            t, f = num[key]["on"], num[key]["floor"]
            r = (rg.get(key) or {}).get("floor") or {}
            num[key]["ref_floor"] = r or None
            if t.get("p99") is None or f.get("p99") is None:
                continue
            tails.append(f"TAIL {g} {key}: ON p99 {p99s(t)} against 2 x floor p99 + 0.01 = {2 * f['p99'] + 0.01:.4f}; floor p99 "
                         f"{p99s(f)}, max {f['max']:.4f}"
                         + (f"; beside, {os.path.basename(a.ref_floor)} floor p99 {p99s(r)}, max {r['max']:.4f} (bound with it "
                            f"{2 * r['p99'] + 0.01:.4f})" if r.get("p99") is not None else ("; beside: no reference floor" if a.ref_floor else ""))
                         + f"; p50 ON {t['p50']:.4f} floor {f['p50']:.4f}" + (f" ref {r['p50']:.4f}" if r.get("p50") is not None else ""))
    table["tail_lines"] = tails
    first_exec = [g for g, _ in GROUPS if g in groups and groups[g].get("d2")]
    verdict = "VOID" if void else ("PASS" if not problems else "FAIL")
    plan = ("three boots OFF-1, ON (SGLANG_PP_PD_EARLY_SEND_EXTERNAL_LINKER=2), OFF-2; floor OFF-1 against OFF-2; ON judged "
            "by its difference to the nearer OFF boot" if three else
            "TWO-BOOT FALLBACK (OFF-1, ON level 2): the holder did not give three boots; floor = OFF-1's second runs for the "
            "re-hits and the twin chains for the first executions")

    def cell(v):
        return "-" if not v or v.get("p50") is None else f"{v['p50']:.4f}/{v['p99']:.4f}/{v['max']:.4f}"
    if a.switch == "idxk4":
        plan = ("IDXK4 pair: OFF-1 (FP8 index keys), ON (K31_IDXK4=1, MXFP4 keys and queries), OFF-2; floor OFF-1 vs OFF-2"
                if three else "IDXK4 pair, two boots: in-boot floors")
    elif a.switch == "idx4emu":
        plan = ("IDX4EMU screen: OFF-1 (FP8 index keys), ON (SGLANG_K31_IDX4EMU=A: FORMAT-M's plain form emulated in the FP8 "
                "cache, keys and extend queries on the MXFP4 grid), OFF-2; floor OFF-1 vs OFF-2"
                if three else "IDX4EMU screen, two boots: in-boot floors")
    elif a.switch == "idx4a":
        plan = ("IDX4A pack: OFF-1 (e4b0d3d85f, switch unset: FP8 index keys as served), ON (SGLANG_K31_IDXFP4A=A: form A, "
                "MXFP4 index keys with 68 B planes, the 4-bit prefill scorer and top-k, MXFP4 prefill queries, the pack after "
                "host loads), OFF-2; floor OFF-1 vs OFF-2" if three else "IDX4A pack, two boots: in-boot floors")
    elif a.switch != "r1":
        plan = ("R2 pair: floor = candidate run 1 against run 2 (A/A); test = the reference against the candidate's nearer run"
                if three else "R2 pair without a second candidate run: numbers only")
    else:
        plan = plan.replace("ON (SGLANG_PP_PD_EARLY_SEND_EXTERNAL_LINKER=2)",
                            "SR (stage release only)" if sr else ("ON (early send only)" if es else "ON (early send level 2 + stage release)"))
    if three and a.line_stat == "off1":
        plan += ("; LINE OF RECORD: ON against OFF-1 on every line (note 2 (a)); ON's difference to the nearer OFF boot and ON "
                 "against OFF-2 are printed beside, not lines")
    head = (f"ACCURACY TOKEN CHECK ({a.switch}): {verdict} ({plan}). "
            + "; ".join(f"{g}: identical outputs {groups[g]['identical_pct']} % (floor {groups[g]['floor_identical_pct']} %), "
                        f"tokens 2..64 identical {groups[g].get('tail_identical_pct')} % (floor {groups[g].get('floor_tail_identical_pct')} %), "
                        f"first-token logprob diff p50/p99/max {cell(groups[g]['d1']['on'])} (floor {cell(groups[g]['d1']['floor'])}), "
                        f"second-token {cell(groups[g]['d2']['on'])} (floor {cell(groups[g]['d2']['floor'])}), right answers ON "
                        f"{groups[g]['right_on']} OFF-1 {groups[g]['right_off1']} of {groups[g]['n']}" for g in first_exec)
            + ". Above the floor's maximum: " + "; ".join(f"{k} {v['above_floor_max_of_its_group']}"
                                                          f"{' against both OFF boots' if both_offs else ''} ({v['vs_off1_only']} against OFF-1 "
                                                          f"alone), allowed {v['allowed']} of {v['of']}" for k, v in counts.items())
            + ". " + (f"Problems ({len(problems)}): " + " | ".join(problems[:6]) if problems else "No rule broken.")
            + (f" Setup lines (also in an OFF boot; not counted): {len(setup)}." if setup else "")
            + (f" VOID: {' | '.join(void)}" if void else ""))
    os.makedirs(a.out, exist_ok=True)
    res = {"verdict": verdict, "three_boots": three, "first_line": head, "problems": problems, "notes": notes,
           "setup_lines": setup, "void": void,
           "outliers": outliers, "table": table,
           "boots": {t: {"logs": b["logs"], "done": b["done"], "req_lines": len(b["reqs"]), "req_offset": b["req_offset"],
                         "bad": b["bad"], "bad_decode": b["bad_decode"], "service": b["service"], "service_all": b.get("service_all"),
                         "idle": b["idle"], "early_on": b["early_on"], "early_n": b["early_n"], "stage_stats": b["stage_stats"],
                         "stage_rel": b["stage_rel"], "idxk4": b["idxk4"], "idx4emu": b["idx4emu"], "fence_on": b["fence_on"], "fence_n": b["fence_n"]}
                     for t, b in boots.items()}}
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    lines = [head, ""]

    def c3(d):
        return "-" if not d or d.get("p50") is None else f"{d['p50']:.4f}/{d['p99']:.4f}/{d['max']:.4f}"
    for n in names:
        t = table[n]
        for which, label in (("test_on_vs_off1", "ON vs OFF-1"), ("floor", "floor"), ("on_vs_off2", "ON vs OFF-2")):
            d = t.get(which)
            if not d or not d.get("n"):
                continue
            lines.append(f"{n:6s} {label:11s} n {d['n']:3d} identical {d['identical_pct']:6.2f} % first token same "
                         f"{d['first_token_same_pct']:6.2f} % | d1 {c3(d['d1'])} | d2 {c3(d['d2'])} | "
                         f"mean abs {c3(d['mad'])} | right {d['right_x']} / {d['right_y']}")
    lines.append("")
    for g, num in groups.items():
        if not num.get("d1"):
            continue
        lines.append(f"GROUP {g}: n {num['n']}, identical {num['identical_pct']} % (floor {num['floor_identical_pct']} %), tokens 2..64 "
                     f"{num.get('tail_identical_pct')} % (floor {num.get('floor_tail_identical_pct')} %), right ON "
                     f"{num['right_on']} OFF-1 {num['right_off1']}; "
                     + "; ".join(f"{k} ON {c3(num[k]['on'])} floor {c3(num[k]['floor'])} above floor max {num[k].get('above_floor_max')} "
                                 f"({num[k].get('above_floor_max_vs_off1_only')} vs OFF-1 alone)" for k in ("d1", "d2", "mad")))
    for g, num in groups.items():
        for which, bn in (num.get("beside") or {}).items():
            if bn.get("d1"):
                lines.append(f"  beside {g} [{which}]: identical {bn['identical_pct']} %, tokens 2..64 {bn.get('tail_identical_pct')} %; "
                             + "; ".join(f"{k} {c3(bn[k]['on'])}" for k in ("d1", "d2", "mad"))
                             + f"; answers lost {bn.get('answers_lost')} gained {bn.get('answers_gained')}")
    lines += [""] + tails
    if table.get("idx4emu_counts"):
        lines += ["", "idx4emu counts: " + json.dumps({r: {k: v for k, v in c.items() if k != "store_calls_by_rank"}
                                                       for r, c in table["idx4emu_counts"]["by_role"].items()})[:3000]]
    lines += ["", "answers lost / gained vs OFF-1 by needle zone: " + json.dumps(table.get("answers_by_zone")),
              "pool loads from the arenas, % of the pass's requests: " + json.dumps(table.get("pool_loads_pct")),
              "early send: " + json.dumps(table.get("early_send")), "stage waits: " + json.dumps(table.get("stage_waits")),
              "notes: " + " | ".join(notes), "problems: " + " | ".join(problems),
              "outliers: " + json.dumps(outliers)[:6000]]
    open(os.path.join(a.out, "result.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
