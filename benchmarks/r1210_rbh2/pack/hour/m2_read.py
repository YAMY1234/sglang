"""m2_read.py OUTDIR LABEL W0HOST:W0PID W1HOST:W1PID: PPH-COW M2 candidates on one finished served step (read-only, named files).
T0 = benchmark.out "NOTICE Phase profiling (profiling) started" (local -08:00; date from the PP0 log's own stamps).
Per worker, per window [T0+a, T0+b) for thirds (0-1200, 1200-2400, 2400-3600), [600,1800) and [600,3600):
 PP0 log: lines, period ms = span*1000/lines, busy = share of lines with #queue-req > 0, new tok/s;
 rank-0 stacks (A2's method, a2_tags.py 3fe9b609): ms per PP0 forward = samples x 1000/Hz / fwd rows, Hz = samples / block span;
 tags: cow = innermost wait@threading.py with a copy_mamba_state frame; kda = innermost wait with mamba2_layer_index and no
 copy_mamba_state; linker = innermost wait with a linker.py frame; all = every sample (= period by construction).
Streams each file once per window set; prints one JSON line per worker."""
import csv, datetime as dt, json, re, sys
O, LAB = sys.argv[1], sys.argv[2]; WS = [("w0",) + tuple(sys.argv[3].split(":")), ("w1",) + tuple(sys.argv[4].split(":"))]
WIN = {"t1": (0, 1200), "t2": (1200, 2400), "t3": (2400, 3600), "k600_1800": (600, 1800), "k600_3600": (600, 3600)}
TZ = dt.timezone(dt.timedelta(hours=-8))
tod = None
for line in open(O + "/logs/benchmark.out", errors="replace"):
    if "Phase profiling (profiling) started" in line:  # the client pads after NOTICE ("NOTICE   Phase ...")
        tod = re.search(r"(\d\d):(\d\d):(\d\d)\.(\d\d\d)", line).groups(); break
PP0 = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) PP0\] Prefill batch, .*?#new-token: (\d+), .*?#queue-req: (\d+),")
for w, host, pid in WS:
    recs = []
    for line in open("%s/logs/%s_prefill_%s.out" % (O, host, w), errors="replace"):
        m = PP0.match(line)
        if m:
            t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ).timestamp()
            recs.append((t, int(m.group(2)), int(m.group(3))))
    t0 = None
    if tod and recs:
        first = dt.datetime.fromtimestamp(recs[0][0], TZ)
        for dd in (0, 1, -1):
            c = (first + dt.timedelta(days=dd)).replace(hour=int(tod[0]), minute=int(tod[1]), second=int(tod[2]), microsecond=int(tod[3]) * 1000)
            if recs[0][0] - 3600 <= c.timestamp() <= recs[-1][0]:
                t0 = c.timestamp(); break
    out = dict(label=LAB, w=w, host=host, pid=pid, t0=t0, pp0_lines_total=len(recs), win={})
    if t0 is None:
        print(json.dumps(out)); continue
    rows = {k: 0 for k in WIN}
    for r in csv.DictReader(open("%s/logs/ppdiag/fwd-pp0-%s.csv" % (O, pid))):
        x = float(r["wall_s"]) - t0
        for k, (a, b) in WIN.items():
            if a <= x < b:
                rows[k] += 1
    cnt = {k: dict(all=0, cow=0, kda=0, linker=0) for k in WIN}; stamps = []; cur = None
    for line in open("%s/logs/ppdiag/stacks-pp0-%s.txt" % (O, pid), errors="replace"):
        if line.startswith("#"):
            cur = float(line[1:].strip()); stamps.append(cur); continue
        if cur is None:
            continue
        x = cur - t0; ks = [k for k, (a, b) in WIN.items() if a <= x < b]
        if not ks:
            continue
        st, _, n = line.rstrip("\n").rpartition(" "); n = int(n); fr = st.split(";")[1:]
        inner = fr[-1] if fr else ""; wt = inner.startswith("wait@threading.py")
        cow = wt and any(f.startswith("copy_mamba_state@") for f in fr)
        kda = wt and not cow and any(f.startswith("mamba2_layer_index@") for f in fr)
        lk = wt and any("@linker.py" in f for f in fr)
        for k in ks:
            c = cnt[k]; c["all"] += n; c["cow"] += n * cow; c["kda"] += n * kda; c["linker"] += n * lk
    for k, (a, b) in WIN.items():
        lo, hi = t0 + a, t0 + b
        L = [r for r in recs if lo <= r[0] < hi]
        ins = [s for s in stamps if lo <= s < hi]; nxt = [s for s in stamps if s >= hi]
        span = ((nxt[0] if nxt else ins[-1]) - ins[0]) if ins else 0.0
        c = cnt[k]; hz = c["all"] / span if span > 0 else 0.0
        kk = 1000.0 / hz / rows[k] if rows[k] and hz > 0 else 0.0
        out["win"][k] = dict(lines=len(L), period_ms=round((b - a) * 1000.0 / len(L), 3) if L else None,
                             busy=round(sum(1 for r in L if r[2] > 0) / len(L), 4) if L else None,
                             new_tok_s=round(sum(r[1] for r in L) / (b - a), 1), fwd_rows=rows[k], samples=c["all"], hz=round(hz, 3),
                             all_ms=round(c["all"] * kk, 3), cow_ms=round(c["cow"] * kk, 3), kda_ms=round(c["kda"] * kk, 3),
                             linker_ms=round(c["linker"] * kk, 3))
    print(json.dumps(out))
