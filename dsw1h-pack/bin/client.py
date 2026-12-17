#!/usr/bin/env python3
"""dsw1 client (standard library only; runs on the claim's head node, outside the container). Two phases against one booted arm:
check: greedy outputs on a fixed prompt set, each pass twice in the same boot (A/A floor): C1 = 8 prompts one at a time,
       C2 = 256 prompts sent at once (64 per DP: fronts up to 96 rows per rank, inside the MPREF and MAXROWS 48-128 bands). 4,096-token prompts,
       64 new tokens, temperature 0, ignore_eos. Writes OUT/check.json (output ids per request and pass).
load:  closed loop per visit of --points (requests in flight = 4 DPs x (R + 1)); each request: a context from the served-mix
       lens file (render/lens-R116.txt, mean 176.8k), stratified to R lengths, scaled down only if the KV pool needs it (<= 85 %);
       output 3,000-9,000 tokens (seeded), ignore_eos. Each visit: --settle s, then a --window s measure window logged to
       OUT/windows.tsv (point, visit, t_settle, t0, t1, in-flight at t0 / t1). Requests carry bootstrap_host 2.2.2.2 (fake transfer).
usage: client.py URL OUT LENSFILE [--points 96,104,112,112,104,96,104,96,112] [--settle 30] [--window 45] [--deadline EPOCH]
       [--phase check|load|both] [--dry]   (--dry: no HTTP; prints the plan, body sizes and timings)"""
import json, os, random, sys, threading, time, urllib.request

a = sys.argv[1:]
opt = {"--points": "96,104,112,112,104,96,104,96,112", "--settle": "30", "--window": "45", "--deadline": "0", "--phase": "both"}
pos, i, DRY = [], 0, False
while i < len(a):
    if a[i] == "--dry":
        DRY = True; i += 1
    elif a[i] in opt:
        opt[a[i]] = a[i + 1]; i += 2
    else:
        pos.append(a[i]); i += 1
URL, OUT, LENS = pos
POINTS = [int(x) for x in opt["--points"].split(",")]
SETTLE, WINDOW, DEADLINE = float(opt["--settle"]), float(opt["--window"]), float(opt["--deadline"])
os.makedirs(OUT, exist_ok=True)
NDP, MAXLEN = 4, 800_000
rng = random.Random(1216)
TOK = ",".join(str(1000 + rng.randrange(150_000)) for _ in range(MAXLEN))  # one shared id string, sliced by length
CUT = [0]
for j, ch in enumerate(TOK):
    if ch == ",":
        CUT.append(j)
CUT.append(len(TOK))  # CUT[L] = end of the first L ids (L >= 1)


def body(n_in, n_out, room, salt):
    ids = TOK[:CUT[n_in]] if salt == 0 else TOK[:CUT[n_in - 1]] + "," + str(1000 + salt % 150_000)  # salt: a distinct last id
    return ('{"input_ids":[%s],"sampling_params":{"max_new_tokens":%d,"ignore_eos":true,"temperature":0.0},'
            '"bootstrap_host":"2.2.2.2","bootstrap_room":%d,"stream":false}' % (ids, n_out, room)).encode()


def post(b, timeout=3600):
    if DRY:
        return {"output_ids": [], "meta_info": {"completion_tokens": 0}}
    req = urllib.request.Request(URL.rstrip("/") + "/generate", data=b, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode())
    return d[0] if isinstance(d, list) else d


def server_tokens():
    if DRY:
        return 24_000_000
    with urllib.request.urlopen(URL.rstrip("/") + "/get_server_info", timeout=60) as r:
        d = json.loads(r.read().decode())
    for k in ("max_total_num_tokens",):
        v = d.get(k) or (d.get("internal_states") or [{}])[0].get(k)
        if v:
            return int(v)
    return 0


room = [10_000_000]


def nroom():
    room[0] += 1
    return room[0]


def check():
    res = {}
    for ph, n, conc in (("C1", 8, 1), ("C2", 256, 256)):
        for ps in ("a", "b"):
            outs = [None] * n
            def one(k):
                try:
                    d = post(body(4096, 64, nroom(), 7919 * (k + 1)))
                    outs[k] = d.get("output_ids") or d.get("text")
                except Exception as e:  # recorded, the verdict reads it
                    outs[k] = "ERR " + type(e).__name__ + ": " + str(e)[:120]
            t0 = time.time()
            if conc == 1:
                for k in range(n):
                    one(k)
            else:
                th = [threading.Thread(target=one, args=(k,)) for k in range(n)]
                [t.start() for t in th]; [t.join() for t in th]
            res[f"{ph}{ps}"] = {"outs": outs, "s": round(time.time() - t0, 2)}
    json.dump(res, open(f"{OUT}/check.json", "w"))
    return {k: v["s"] for k, v in res.items()}


def load():
    base = [int(x) for x in open(LENS).read().strip().split(",")][::4]  # 116 per-DP contexts (served mix, dgrace2 stage-ab2)
    srt = sorted(base)
    cap = server_tokens()
    lock, st = threading.Lock(), {"inflight": 0, "sent": 0, "done": 0, "err": 0, "err_row": 0, "first_err": ""}
    stop = threading.Event()
    plan = {}
    for R in sorted(set(POINTS)):
        ctx = [srt[min(len(srt) - 1, int((j + 0.5) * len(srt) / R))] for j in range(R)]
        need = sum(ctx) + R * 9000
        f = min(1.0, 0.85 * cap / need) if cap else 1.0
        ctx = [max(4096, int(c * f) // 64 * 64) for c in ctx]
        random.Random(R).shuffle(ctx)
        plan[R] = {"ctx": ctx, "scale": round(f, 4), "kv_need_per_dp": sum(ctx) + R * 9000, "kv_tokens": cap}
    orng = random.Random(7)

    def one(R, k):
        ok = False
        try:
            post(body(plan[R]["ctx"][k % R], orng.randint(3000, 9000), nroom(), k + 1)); ok = True
        except Exception as e:
            why = type(e).__name__ + ": " + str(e)[:160]
        with lock:
            st["inflight"] -= 1
            if ok:
                st["done"] += 1; st["err_row"] = 0
            else:
                st["err"] += 1; st["err_row"] += 1; st["first_err"] = st["first_err"] or why
                if st["err_row"] >= 10:
                    stop.set()
    k = [0]

    def topup(R):
        with lock:
            need = max(0, NDP * (R + 1) - st["inflight"]); st["inflight"] += need; st["sent"] += need
        for _ in range(need):
            if DRY:
                with lock:
                    st["inflight"] -= 1; st["done"] += 1
            else:
                threading.Thread(target=one, args=(R, k[0]), daemon=True).start()
            k[0] += 1

    def hold(R, dur):
        end = time.time() + (0.01 if DRY else dur)
        while time.time() < end:
            if stop.is_set() or (DEADLINE and time.time() >= DEADLINE):
                return False
            topup(R); time.sleep(0.05)
        return True
    wf = open(f"{OUT}/windows.tsv", "w")
    visits, alive = {}, True
    for R in POINTS:
        w0 = time.time()
        while not DRY and st["inflight"] > NDP * (R + 1) and time.time() - w0 < 90 and not stop.is_set():
            time.sleep(0.2)  # going down: let requests finish (no top-up) before the settle
        ts = time.time()
        alive = hold(R, SETTLE)
        t0, f0 = time.time(), st["inflight"]
        alive = alive and hold(R, WINDOW)
        visits[R] = visits.get(R, 0) + 1
        wf.write(f"{R}\t{visits[R]}\t{ts:.1f}\t{t0:.1f}\t{time.time():.1f}\t{f0}\t{st['inflight']}\t{int(alive)}\n"); wf.flush()
        if not alive:
            break
    wf.close()
    return {"plan": {R: {k2: v for k2, v in p.items() if k2 != "ctx"} | {"ctx_mean": round(sum(p["ctx"]) / R)} for R, p in plan.items()},
            "stats": {k2: v for k2, v in st.items()}, "visits": visits, "stopped_on_errors": stop.is_set(), "complete": alive}


summ = {"url": URL, "points": POINTS, "settle": SETTLE, "window": WINDOW, "dry": DRY}
t = time.time()
if opt["--phase"] in ("check", "both"):
    summ["check_s"] = check()
if opt["--phase"] in ("load", "both"):
    summ["load"] = load()
summ["wall_s"] = round(time.time() - t, 1)
if DRY:
    summ["body_bytes_mean_ctx"] = len(body(176_768, 6000, 1, 1))
json.dump(summ, open(f"{OUT}/client-summary.json", "w"), default=str)
print(json.dumps(summ, default=str)[:1500])
sys.exit(4 if summ.get("load", {}).get("stopped_on_errors") else 0)
