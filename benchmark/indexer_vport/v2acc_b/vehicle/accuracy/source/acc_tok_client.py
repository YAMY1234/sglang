#!/usr/bin/env python3
"""k31-accuracy token check, the client of one boot (2026-12-01; a copy of the port's pd7_ea_client.py, sha256 of the
original in pack/MANIFEST). Runs as the recipe's eval_pre_command in --accuracy mode (real speculative acceptance), in the
eval's container on the head node, before GSM8K's warm and scored passes; standard library only.

    acc_tok_client.py <pack dir> <out dir> <endpoint> <boot> [<plan> [<budget s> [<pad requests> [<L concurrency> [<RC NxR>]]]]]

<pack dir>/prompts.json  the set (acc_prompts.py, = the port's pd7_ea_prompts.py); <boot> off1 | on | off2 | cand1 | cand2 |
ref; <plan> three (default) | two (OFF-1 then also runs the extras L.r2 / TT.r2 and the twins, the two-boot floors);
<budget s> the seconds this client may take before GSM8K starts (default 2100); <pad requests> the PAD pass (default 3,800:
the early-send count line prints every 4,096 sends; 0 skips it, e.g. the indexer check); <L concurrency> the cold long
pass L (default 1; 32 = cold long prompts at once: chunked prefills interleave while chunks are early-sent, lead 02:23Z);
<RC NxR> (default 0 = off; lead 02:58Z item 3) after the passes, before PAD: N long singles spread over their lengths, each
sent R times in a row at concurrency 1, every send with its own cache_salt so the prefix cache cannot match it;
records in <out>/RC.records (not .jsonl: the comparison's passes stay as they are), summary in DONE.json "rc_pass". The pass
stops at once when a send comes back with cached tokens (the key is not honoured somewhere: not cold) or with an error.

Passes of a boot (concurrency 1 unless said; the long singles L between a chain's turns push it off the prefill
device, so the next turn loads its prefix from the arenas):
  1 T1    the chains' first turns, cold                 5 T3    third turns: prefix from the arenas + 1-2k new tokens
  2 L     the long singles, cold                        6 L.c   the long singles at concurrency 32: re-hit
  3 T2    second turns: prefix from the arenas +        7 TT.r1 second, then third turns again: re-hit at the second
          a short or a two-to-three-chunk new part              newest and at the newest end
  4 L.r1  the long singles again: re-hit                extras (control.extras): 8 L.r2, 9 TT.r2
With plan "two" the twin chains run inside passes 1, 3 and 5.
Last pass of every boot, PAD: control.pad (default 3,800) tiny text prompts, all different, max_tokens 4, concurrency
64, no logprobs: K25 prints its early-send count only every 4,096 sends, and the passes above send about 430.
Per request one JSON line in <out>/<pass>.jsonl: timing, HTTP status, usage (prompt, cached, completion tokens), the
output tokens, each token's logprob and the top-1 token with its logprob, the text, right answer or not.
Exit 0 with <out>/DONE.json; exit 3 with <out>/NO_LOGPROBS.json when the first answer carries no logprobs (nothing else
is sent); exit 4 after 10 failed requests in a row. <out>/RUN_EVAL is created when control.gsm8k is set and time is left."""
import concurrent.futures as cf
import json
import os
import re
import sys
import time
import urllib.request

MAX_TOKENS, CONC, TIMEOUT = 64, 32, 900
PASS_NAMES = ("T1", "L", "T2", "L.r1", "T3", "L.c", "TT.r1", "L.r2", "TT.r2")
PAD_CONC, PAD_TOKENS = 64, 4
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROBE = "Registry 0, part 0. Each entry lists a station and its access code.\nEntry 00001: station Kato-11 has access code 271828.\nQuestion: what is the access code of station Kato-11?\nAnswer:"


def utc(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def parse_logprobs(lp):
    """(tokens, chosen logprobs, top-1 [token, logprob]) from either OpenAI shape, or None when there are none."""
    if not isinstance(lp, dict):
        return None
    if isinstance(lp.get("tokens"), list) and isinstance(lp.get("token_logprobs"), list):  # completions shape
        top = []
        for d in lp.get("top_logprobs") or []:
            if isinstance(d, dict) and d:
                k = max(d, key=lambda x: d[x])
                top.append([k, d[k]])
            else:
                top.append(None)
        return lp["tokens"], lp["token_logprobs"], top
    if isinstance(lp.get("content"), list) and lp["content"]:  # chat shape
        toks, lps, top = [], [], []
        for c in lp["content"]:
            toks.append(c.get("token"))
            lps.append(c.get("logprob"))
            t = c.get("top_logprobs") or []
            best = max(t, key=lambda x: x.get("logprob", -1e9)) if t else None
            top.append([best.get("token"), best.get("logprob")] if best else None)
        return toks, lps, top
    return None


class Client:
    def __init__(self, url, model):
        self.url, self.model = url, model

    def ask(self, prompt, extra=None):
        """One completion: a record with the status, the usage, the tokens and their logprobs (never raises)."""
        body = {"model": self.model, "prompt": prompt, "max_tokens": MAX_TOKENS, "temperature": 0, "logprobs": 1,
                "stream": False}
        body.update(extra or {})
        body = {k: v for k, v in body.items() if v is not None}
        rec = {"t_start": time.time()}
        try:
            req = urllib.request.Request(self.url + "/v1/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with OPEN.open(req, timeout=TIMEOUT) as r:
                rec["status"] = r.status
                d = json.loads(r.read())
            ch = (d.get("choices") or [{}])[0]
            u = d.get("usage") or {}
            rec.update(prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                       cached_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                       finish=ch.get("finish_reason"), text=ch.get("text"))
            p = parse_logprobs(ch.get("logprobs"))
            if p:
                rec.update(tokens=p[0], logprobs=p[1], top=p[2])
            else:
                rec["raw_logprobs"] = ch.get("logprobs")
                rec["choice_keys"] = sorted(ch)
        except Exception as e:
            rec["error"] = repr(e)[:300]
            body_text = getattr(e, "read", lambda: b"")()
            if body_text:
                rec["error_body"] = body_text[:400].decode(errors="replace")
        rec["t_end"] = time.time()
        return rec


def run_shr(c, ea, out, seg, byid, deadline, say):
    """SHR (R1 amendment, lead 12:1xZ): long prompts that share exactly one 64-token first page and have a cold body of
    3+ chunks. SHR.1: header B + body at concurrency 1 (reference: the page-1 owner has finished); SHR.c: header A (AgentX's
    page 1) + the same bodies at concurrency `conc` (page 1 owned by a request still in flight). Different headers keep the
    two passes from reusing each other's bodies. Records go to SHR.1.records / SHR.c.records (not .jsonl: the registered
    comparison's passes stay as they are); the summary goes to DONE.json "shr_pass"."""
    cfg = json.load(open(os.path.join(ea, "shr.json")))
    ha, hb, conc = cfg["header_a"], cfg["header_b"], int(cfg.get("conc", 32))
    items = [byid[i] for i in cfg["ids"] if i in byid]
    s = {"version": cfg.get("version"), "n": len(items), "conc": conc, "start": utc(), "stopped": None, "passes": []}
    if len(ha) != 64 or len(hb) != 64 or ha == hb:
        s["stopped"] = "bad headers"
        return s
    need = int(cfg.get("need_s", 480))
    if time.time() + need > deadline - 900:
        s["stopped"] = f"no time: need {need} s"
        return s

    def one(name, i, p, head):
        ids = head + [x for g in p["segs"] for x in seg[g]]
        rec = c.ask(ids)
        m = re.search(r"\d{6}", rec.get("text") or "")
        rec.update({"pass": name, "i": i, "id": p["id"], "cls": p["cls"], "prompt_len": len(ids), "answer": p["answer"],
                    "answer_found": m[0] if m else None, "answer_ok": bool(m) and m[0] == p["answer"]})
        return rec

    for name, head, k in (("SHR.1", hb, 1), ("SHR.c", ha, conc)):
        t0, recs = time.time(), []
        with open(os.path.join(out, name + ".records"), "w", buffering=1) as f:
            with cf.ThreadPoolExecutor(k) as ex:
                for rec in ex.map(lambda ip: one(name, ip[0], ip[1], head), list(enumerate(items))):
                    f.write(json.dumps(rec) + "\n")
                    recs.append(rec)
        ok = [r for r in recs if not r.get("error")]
        p = {"pass": name, "n": len(recs), "errors": len(recs) - len(ok), "concurrency": k,
             "seconds": round(time.time() - t0, 1), "start": utc(t0), "end": utc(),
             "answers_right": sum(r["answer_ok"] for r in ok)}
        s["passes"].append(p)
        say(event="shr_pass", **p)
        if p["errors"]:
            s["stopped"] = f"{name}: {p['errors']} errors"
            break
    s["end"] = utc()
    return s


def main():
    ea, out, url, boot = sys.argv[1:5]
    plan = sys.argv[5] if len(sys.argv) > 5 else "three"
    budget = int(sys.argv[6]) if len(sys.argv) > 6 else 2100
    pad = int(sys.argv[7]) if len(sys.argv) > 7 else 3800
    lconc = int(sys.argv[8]) if len(sys.argv) > 8 else 1
    rc_n, rc_r = (int(x) for x in sys.argv[9].split("x")) if len(sys.argv) > 9 and "x" in sys.argv[9] else (0, 0)
    shr = len(sys.argv) > 10 and sys.argv[10] == "shr"  # R1 SHR case (lead 12:1xZ): <pack>/shr.json, after RC, before PAD
    assert plan in ("three", "two"), plan
    os.makedirs(out, exist_ok=True)
    t_begin = time.time()
    url = url.rstrip("/")
    only = [x for x in os.environ.get("ACC_PASSES", "").split(",") if x]  # pass selector (IDXFP4-BUILD SCREEN-A); unset: all
    control = {"plan": plan, "boot": boot, "extras": plan == "two" and boot in ("off1", "cand1"), "gsm8k": True,
               "pad": pad, "deadline_epoch": int(t_begin + budget + 660), "passes_only": only or None}  # (660 s for the eval)
    log = open(os.path.join(out, "client.log"), "a", buffering=1)

    def say(**kw):
        log.write(json.dumps({"utc": utc(), **kw}) + "\n")

    say(event="start", url=url, control=control, pid=os.getpid())
    if set(only) - set(PASS_NAMES):  # a misspelt name ends the boot without DONE.json (the comparison reads it as VOID)
        say(event="abort", why=f"ACC_PASSES names no pass: {sorted(set(only) - set(PASS_NAMES))}; passes are {PASS_NAMES}")
        return 2
    model = os.environ.get("MODEL") or os.environ.get("SERVED_MODEL_NAME")
    for _ in range(60):  # (the harness's health gate has passed; the model list is only read for the served name)
        try:
            with OPEN.open(url + "/v1/models", timeout=10) as r:
                model = json.loads(r.read())["data"][0]["id"]
            break
        except Exception as e:
            say(event="models_wait", error=repr(e)[:160])
            time.sleep(5)
    c = Client(url, model)
    # the probe: one tiny request, the same in every boot; its answer must carry logprobs
    probe = c.ask(PROBE)
    json.dump(probe, open(os.path.join(out, "probe.json"), "w"), indent=1)
    say(event="probe", status=probe.get("status"), error=probe.get("error"), has_logprobs="logprobs" in probe,
        tokens=(probe.get("tokens") or [])[:8], cached=probe.get("cached_tokens"))
    if "logprobs" not in probe or not probe.get("logprobs"):
        json.dump({"utc": utc(), "why": "the first answer carries no per-token logprobs", "answer": probe},
                  open(os.path.join(out, "NO_LOGPROBS.json"), "w"), indent=1)
        return 3
    t = time.time()
    data = json.load(open(os.path.join(ea, "prompts.json")))
    seg = data["segments"]
    say(event="loaded", prompts=len(data["prompts"]), seconds=round(time.time() - t, 1))
    by = {}
    for p in data["prompts"]:
        by.setdefault(p["cls"], []).append(p)
    two = control.get("plan") == "two"
    passes = [("T1", by["T1"] + (by.get("T1w", []) if two else []), 1), ("L", by["L"], lconc),
              ("T2", by["T2"] + (by.get("T2w", []) if two else []), 1), ("L.r1", by["L"], 1),
              ("T3", by["T3"] + (by.get("T3w", []) if two else []), 1), ("L.c", by["L"], CONC),
              ("TT.r1", by["T2"] + by["T3"], 1)]
    extras = [("L.r2", by["L"], 1), ("TT.r2", by["T2"] + by["T3"], 1)] if control.get("extras") else []
    if only:
        passes, extras = [p for p in passes if p[0] in only], [p for p in extras if p[0] in only]
    deadline = control.get("deadline_epoch") or (t_begin + 3600)
    summary, bad_run, per_req = [], [0], []

    def one(name, i, p):
        ids = [x for s in p["segs"] for x in seg[s]]
        rec = c.ask(ids)
        text = rec.get("text") or ""
        m = re.search(r"\d{6}", text)
        rec.update({"pass": name, "i": i, "id": p["id"], "cls": p["cls"], "prompt_len": len(ids), "answer": p["answer"],
                    "answer_found": m[0] if m else None, "answer_ok": bool(m) and m[0] == p["answer"]})
        return rec

    def run(name, items, conc):
        t0 = time.time()
        recs = []
        with open(os.path.join(out, name + ".jsonl"), "w", buffering=1) as f:
            if conc == 1:
                for i, p in enumerate(items):
                    rec = one(name, i, p)
                    f.write(json.dumps(rec) + "\n")
                    recs.append(rec)
                    bad_run[0] = bad_run[0] + 1 if rec.get("error") else 0
                    if bad_run[0] >= 10:
                        say(event="abort", why="10 failed requests in a row", last=rec.get("error"))
                        return None
            else:
                with cf.ThreadPoolExecutor(conc) as ex:
                    for rec in ex.map(lambda ip: one(name, ip[0], ip[1]), list(enumerate(items))):
                        f.write(json.dumps(rec) + "\n")
                        recs.append(rec)
        ok = [r for r in recs if not r.get("error")]
        s = {"pass": name, "n": len(recs), "errors": len(recs) - len(ok), "concurrency": conc,
             "seconds": round(time.time() - t0, 1), "start": utc(t0), "end": utc(),
             "s_per_request_mean": round(sum(r["t_end"] - r["t_start"] for r in recs) / max(1, len(recs)), 2),
             "cached_share_pct": round(100 * sum(r.get("cached_tokens") or 0 for r in ok)
                                       / max(1, sum(r.get("prompt_tokens") or 0 for r in ok)), 2),
             "answers_right": sum(r["answer_ok"] for r in ok), "with_logprobs": sum(bool(r.get("logprobs")) for r in ok),
             "tokens_64": sum(len(r.get("tokens") or []) == MAX_TOKENS for r in ok)}
        summary.append(s)
        per_req.append(s["s_per_request_mean"])
        say(event="pass", **s)
        return s

    rc = 0
    for name, items, conc in passes:
        if run(name, items, conc) is None:
            rc = 4
            break
    skipped = []
    if rc == 0:
        for name, items, conc in extras:  # only while they fit before the deadline (their time from the passes so far)
            need = len(items) * (sum(per_req) / len(per_req)) * 1.2 + 60
            if time.time() + need > deadline:
                skipped.append(name)
                say(event="skip", name=name, need_s=round(need), left_s=round(deadline - time.time()))
                continue
            if run(name, items, conc) is None:
                rc = 4
                break
    rc_sum = None
    if rc == 0 and rc_n > 0:  # RC: the same cold multi-chunk prompt R times (repeat-cold; output reproducibility in one boot)
        ls = sorted(by["L"], key=lambda p: p["tokens"])
        pick = [ls[round(j * (len(ls) - 1) / max(1, rc_n - 1))] for j in range(min(rc_n, len(ls)))]
        c1 = [x["s_per_request_mean"] for x in summary if x.get("concurrency") == 1]  # (RC sends one at a time: a c32 pass's
        need = rc_n * rc_r * (max(c1) if c1 else 10) * 1.5 + 60  # per-request latency is not its cost; 12-02 05:00Z)
        rc_sum = {"n": rc_n, "r": rc_r, "need_s": round(need), "sent": 0, "cold": 0, "errors": 0, "stopped": None,
                  "start": utc()}
        if time.time() + need > deadline - 900:
            rc_sum["stopped"] = "no time"
        else:
            t0 = time.time()
            with open(os.path.join(out, "RC.records"), "w", buffering=1) as f:
                for j, p in enumerate(pick):
                    ids = [x for s_ in p["segs"] for x in seg[s_]]
                    for r_ in range(rc_r):
                        key = f"accrc-{boot}-{int(t_begin)}-{j}-{r_}"
                        rec = c.ask(ids, {"cache_salt": key})  # (the Dynamo frontend 400s on extra_key; cache_salt
                        # is honoured end to end: K25 on LHR 06:18Z, a salted repeat cold, the same salt again cached)
                        text = rec.get("text") or ""
                        m = re.search(r"\d{6}", text)
                        rec.update({"pass": "RC", "j": j, "rep": r_, "id": p["id"], "cls": p["cls"], "prompt_len": len(ids),
                                    "key": key, "answer": p["answer"], "answer_ok": bool(m) and m[0] == p["answer"]})
                        f.write(json.dumps(rec) + "\n")
                        rc_sum["sent"] += 1
                        if rec.get("error"):
                            rc_sum["errors"] += 1
                            rc_sum["stopped"] = "error: " + str(rec.get("error_body") or rec["error"])[:200]
                            break
                        if (rec.get("cached_tokens") or 0) > 0:
                            rc_sum["stopped"] = f"not cold: cached {rec.get('cached_tokens')} of {rec.get('prompt_tokens')}"
                            break
                        rc_sum["cold"] += 1
                    if rc_sum["stopped"]:
                        break
            rc_sum["seconds"] = round(time.time() - t0, 1)
        rc_sum["end"] = utc()
        say(event="rc", **rc_sum)
    shr_sum = None
    if rc == 0 and shr and os.path.exists(os.path.join(ea, "shr.json")):
        try:  # (an SHR failure must not touch R1's registered passes, PAD or GSM8K)
            shr_sum = run_shr(c, ea, out, seg, {p["id"]: p for p in data["prompts"]}, deadline, say)
        except Exception as e:
            shr_sum = {"stopped": "exception: " + repr(e)[:300]}
        say(event="shr", **shr_sum)
    if rc == 0 and int(control.get("pad", 3800)) > 0:  # PAD: enough sends for the early-send count line
        import threading
        n_pad, t0, lock, nxt, stats = int(control.get("pad", 3800)), time.time(), threading.Lock(), [0], {"ok": 0, "err": 0, "right": 0}
        stop_at = deadline - (660 if control.get("gsm8k") else 120)
        f = open(os.path.join(out, "PAD.jsonl"), "w", buffering=1)

        def worker():
            while True:
                with lock:
                    i = nxt[0]
                    if i >= n_pad or time.time() > stop_at:
                        return
                    nxt[0] += 1
                code = 100000 + i
                rec = c.ask(PROBE.replace("Registry 0,", "Registry 9,").replace("271828", str(code)),
                            {"max_tokens": PAD_TOKENS, "logprobs": None})
                right = str(code) in (rec.get("text") or "")
                with lock:
                    stats["err" if rec.get("error") else "ok"] += 1
                    stats["right"] += right
                    f.write(json.dumps({"i": i, "t_start": rec["t_start"], "t_end": rec["t_end"], "status": rec.get("status"),
                                        "error": rec.get("error"), "cached_tokens": rec.get("cached_tokens"),
                                        "prompt_tokens": rec.get("prompt_tokens"), "right": right}) + "\n")
        th = [threading.Thread(target=worker, daemon=True) for _ in range(PAD_CONC)]
        for x in th:
            x.start()
        for x in th:
            x.join()
        f.close()
        s = {"pass": "PAD", "n": stats["ok"] + stats["err"], "asked": n_pad, "errors": stats["err"], "concurrency": PAD_CONC,
             "seconds": round(time.time() - t0, 1), "start": utc(t0), "end": utc(), "answers_right": stats["right"]}
        summary.append(s)
        say(event="pass", **s)
    eval_ok = bool(control.get("gsm8k")) and rc == 0 and deadline - time.time() >= 600
    if eval_ok:
        open(os.path.join(out, "RUN_EVAL"), "w").write(utc() + "\n")
    done = {"utc": utc(), "rc": rc, "control": control, "model": model, "url": url, "seconds": round(time.time() - t_begin, 1),
            "passes": summary, "skipped": skipped, "rc_pass": rc_sum, "shr_pass": shr_sum, "run_eval": eval_ok,
            "probe_tokens": (probe.get("tokens") or [])[:8]}
    json.dump(done, open(os.path.join(out, "DONE.json"), "w"), indent=1)
    say(event="done", rc=rc, seconds=done["seconds"], run_eval=eval_ok, skipped=skipped)
    return rc


if __name__ == "__main__":
    sys.exit(main())
