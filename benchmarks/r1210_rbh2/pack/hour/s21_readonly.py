"""Pure read-only parser/command definitions extracted unchanged from /home/yangminl/Documents/Projects/current/kimi31pro-rubin-pp/analysis/atrium-port-1201/bin/drive_ab-9a36418b.py
source sha256 9a36418bf2d803173e3d0d10bce7ebd32c778249329018c6a5a5e026592c5914; no driver imported or started."""
import ast, os, re, shlex

FENCE_LINE = ("PP PD prefill: every KV transfer read waits for the forward that wrote its rows, and a failed room is "
              "freed once its transfer drains (SGLANG_PP_PD_FENCE_TRANSFER_READS).")

FENCE_TIMEOUT = "PP PD fence: room "

FENCE_STATS_RE = re.compile(r"PP PD fence: (\{[^}]*\}) \(since boot\)")

FENCE_BACKEND = "SGLANG_PP_PD_FENCE_TRANSFER_READS: the "

P9_PART = "12,12,12,12,12,12,12,9"

K31_LAYERS, K31_DSA, KV_B_PER_TOKEN_DSA = 93, frozenset(range(3, 92, 4)) | {92}, 708

P9_PROOF = {"partition": P9_PART, "workers": 2, "stages": 8, "weights_gb": {"0": [185.0, 187.0], "7": [150.0, 152.0]},
            "kv_tokens": [10_500_000, 10_720_000], "ce_slot_mib": [674, 898, 1346, 1570, 2018, 2466, 2690],
            "ref_mamba_gb": {**{str(r): [0.42, 11.87] for r in range(7)}, "7": [0.28, 7.91]}, "ref_max_total": 7889408}

FIX_DEF_RE = "^def _send_before_checkpoint("

FIX_INIT = "/aria-framework-source/sglang/sglang/__init__.py"

FIX_SITEPKG = "site-packages/sglang/srt"

FIX_TREE = "Tree cache initialized: source=default impl=UnifiedRadixCache"

FIX_MOUNT = "/aria-framework-source/sglang"

def fix_proof_cmd(run, logs):
    """The fix proof's one read: the run dir's overlay.patch sha, the host side of the step's config.yaml (next to logs/)
    overlay-src mount and
    its disaggregation/prefill.py def count, then per prefill log the __init__ / site-packages counts, the tree-cache
    lines and the fence lines (FCFILE / FC, as fence_check)."""
    q = shlex.quote
    return (f"cd {q(run)} 2>/dev/null && echo \"FXSHA $(sha256sum overlay.patch 2>/dev/null | cut -c1-64)\"; "
            f"m=$(grep -oE '[^\" ]*/overlay-src/python:{FIX_MOUNT}' {q(os.path.dirname(logs.rstrip('/')))}/config.yaml "
            "2>/dev/null | head -n 1); "
            "m=${m%%:*}; echo \"FXMOUNT $m\"; f=\"$m/sglang/srt/disaggregation/prefill.py\"; "
            "if [ -n \"$m\" ] && [ -f \"$f\" ]; then echo \"FXDEF $(grep -c " + q(FIX_DEF_RE) + " \"$f\")\"; "
            "else echo 'FXDEF missing'; fi; "
            f"cd {q(logs)} 2>/dev/null && for f in *_prefill_w*.out; do [ -f \"$f\" ] || continue; echo \"FCFILE $f\"; "
            "echo \"FXLOG $f $(nice -n 15 grep -acF " + q(FIX_INIT) + " \"$f\") $(nice -n 15 grep -acF "
            + q(FIX_SITEPKG) + " \"$f\")\"; nice -n 15 grep -a -F " + q(FIX_TREE) + " \"$f\" | head -n 32 | "
            "sed \"s|^|FXT $f |\"; nice -n 15 grep -a -F " + q(FENCE_LINE) + " \"$f\" | head -n 16 | "
            "sed \"s|^|FC $f |\"; done; echo FXEND")

def fix_boot_proof(text, proof, run, pworkers, pnodes):
    """fix_proof_cmd's text -> (ok, record). ok needs (a) overlay.patch == proof['overlay_sha']; (b) config.yaml mounts
    <run>/overlay-src/python at FIX_MOUNT and that tree's prefill.py has exactly one FIX_DEF_RE line; (c) pnodes prefill
    logs, each with the FIX_INIT path and no FIX_SITEPKG line; (d) the FIX_TREE line and the fence line on PP0-7 of
    every worker. An empty or cut read fails."""
    sha = mount = dfn = None
    logs, tree = {}, set()
    for line in text.split("\n"):
        parts = line.split(" ", 2)
        if parts[0] in ("FXSHA", "FXMOUNT", "FXDEF"):
            v = parts[1].strip() if len(parts) > 1 else ""
            sha, mount, dfn = (v, mount, dfn) if parts[0] == "FXSHA" else (sha, v, dfn) if parts[0] == "FXMOUNT" else (
                sha, mount, v)
        elif parts[0] == "FXLOG" and len(parts) == 3:
            c = (parts[2].split() + ["", ""])[:2]
            logs[parts[1]] = [int(x) if x.isdigit() else -1 for x in c]
        elif parts[0] == "FXT" and len(parts) == 3:
            k = sr_key(parts[1], parts[2]).split()
            tree.add(" ".join(k[:1] + [t for t in k[1:] if SR_PP.fullmatch(t)]))
    fence = fence_parse(text, pworkers)
    want = {f"w{j} PP{k}" for j in range(pworkers) for k in range(SR_STAGES)}
    bad, mount_want = [], run.rstrip("/") + "/overlay-src/python"
    if sha != proof["overlay_sha"]:
        bad.append(f"(a) overlay.patch sha256 {(sha or 'unreadable')[:16]}, expected {proof['overlay_sha'][:16]}")
    if (mount or "").rstrip("/") != mount_want:
        bad.append(f"(b) config.yaml mounts {mount or 'no overlay-src tree'} at {FIX_MOUNT}, expected {mount_want}")
    if dfn != "1":
        bad.append(f"(b) the mounted prefill.py has {dfn if dfn is not None else 'unread'} "
                   f"'{FIX_DEF_RE[1:]}' lines, expected 1")
    if len(logs) != pnodes:
        bad.append(f"(c) {len(logs)} prefill logs, expected {pnodes}")
    for f, (n_init, n_site) in sorted(logs.items()):
        if n_init < 1:
            bad.append(f"(c) {f} lacks {FIX_INIT}")
        if n_site != 0:
            bad.append(f"(c) {f} has {n_site} {FIX_SITEPKG} lines")
    if want - tree:
        bad.append(f"(d) no '{FIX_TREE}' line on {sorted(want - tree)[:8]}")
    if not fence["engaged"]:
        bad.append(f"(d) no fence line on {fence['missing'] or 'any rank'}")
    return not bad, {"overlay_sha": sha, "expected_sha": proof["overlay_sha"][:16], "mount": mount, "def_count": dfn,
                     "logs": logs, "tree_ranks": len(tree & want), "fence_ranks": fence["ranks"],
                     "read_complete": "FXEND" in text.split("\n"), "bad": bad}

PP_W_RE = re.compile(r"^(?:\S*/)?\S+?_prefill_w(\d+)\.out:\[[^\]]*\bPP(\d+)\] Load weight end\..*?type=([^,]+),"
                     r".*?mem usage=([0-9.]+) GB")

PP_KV_RE = re.compile(r"^(?:\S*/)?\S+?_prefill_w(\d+)\.out:\[[^\]]*\bPP(\d+)\] KV Cache is allocated\..*?"
                      r"#tokens: (\d+), KV size: ([0-9.]+) GB")

PP_MB_RE = re.compile(r"^(?:\S*/)?\S+?_prefill_w(\d+)\.out:\[[^\]]*\bPP(\d+)\] Mamba Cache is allocated\..*?"
                      r"conv_state size: ([0-9.]+) ?GB, ssm_state size: ([0-9.]+) ?GB")

PP_MT_RE = re.compile(r"^(?:\S*/)?\S+?_prefill_w(\d+)\.out:\[[^\]]*\bPP(\d+)\] max_total_num_tokens=(\d+),")

PP_CR_RE = re.compile(r"^(?:\S*/)?\S+?_prefill_w(\d+)\.out:\[[^\]]*\bPP(\d+)\] PP CE push on PP\d+: \d+ slots x .*, "
                      r"launch credit (\d+)\s*$")

PP_CE_RE = re.compile(r"^(?:\S*/)?\S+?_prefill_w(\d+)\.out:\[[^\]]*\bPP(\d+)\] PP CE push on PP\d+: \d+ slots x (\d+) MiB "
                      r"input ring, copy-engine pushes to PP(?:\d+|-) \((\d+|-) MiB slots\)")

def pp_dsa_per_stage(part):
    """DSA layers on each stage of a prefill partition 'n0,n1,...' (K3.1: 93 layers, DSA = K31_DSA)."""
    n = [int(x) for x in part.split(",")]
    assert sum(n) == K31_LAYERS, f"partition {part} has {sum(n)} layers, not {K31_LAYERS}"
    e = [sum(n[:i]) for i in range(len(n) + 1)]
    return [len(K31_DSA & set(range(e[i], e[i + 1]))) for i in range(len(n))]

def pp_boot_proof(text, proof):
    """Lead 22:11Z (KP3-PARTITION) boot proof, log half. text: `grep -H` lines of <logs>/*_prefill_w*.out. Every worker x
    stage of proof (never the lines seen) needs its main model's 'Load weight end' (PP7's DFlash2 draft line is skipped by
    its type) and its main KV pool (the largest #tokens: PP7 also allocates the draft's 58,816-token pool); the stages in
    proof['weights_gb'] within [lo, hi] GB on every worker; one main #tokens on all ranks, inside proof['kv_tokens'];
    every main KV == the stage's DSA layers (pp_dsa_per_stage) x 708 B x #tokens in GiB (+-0.005). -> (ok, record)"""
    wts, kvs = {}, {}
    for line in text.splitlines():
        m = PP_W_RE.match(line)
        if m and "Draft" not in m[3]:
            wts[(int(m[1]), int(m[2]))] = float(m[4])
        m = PP_KV_RE.match(line)
        if m and ((int(m[1]), int(m[2])) not in kvs or int(m[3]) >= kvs[(int(m[1]), int(m[2]))][0]):
            kvs[(int(m[1]), int(m[2]))] = (int(m[3]), float(m[4]))
    want = [(w, r) for w in range(proof["workers"]) for r in range(proof["stages"])]
    bad = [f"w{w} PP{r}: no main-model 'Load weight end' line" for w, r in want if (w, r) not in wts]
    bad += [f"w{w} PP{r}: no 'KV Cache is allocated' line" for w, r in want if (w, r) not in kvs]
    for r, (lo, hi) in proof["weights_gb"].items():
        bad += [f"w{w} PP{r}: weights {wts[(w, int(r))]:.2f} GB outside [{lo}, {hi}]" for w in range(proof["workers"])
                if (w, int(r)) in wts and not lo <= wts[(w, int(r))] <= hi]
    dsa, (tlo, thi) = pp_dsa_per_stage(proof["partition"]), proof["kv_tokens"]
    main = [(w, r, *kvs[(w, r)]) for w, r in want if (w, r) in kvs]
    toks = sorted({n for _, _, n, _ in main})
    if len(toks) > 1:
        bad.append(f"main KV #tokens differ across ranks: {toks}")
    bad += [f"w{w} PP{r}: KV #tokens {n} outside the row's [{tlo}, {thi}]" for w, r, n, _ in main if not tlo <= n <= thi]
    bad += [f"w{w} PP{r}: KV {g:.2f} GB (#tokens {n}), want {dsa[r]} DSA x {KV_B_PER_TOKEN_DSA} B x #tokens = "
            f"{dsa[r] * KV_B_PER_TOKEN_DSA * n / 2 ** 30:.2f}" for w, r, n, g in main
            if abs(g - dsa[r] * KV_B_PER_TOKEN_DSA * n / 2 ** 30) > 0.005 + 1e-9]
    # lead 22:42Z: the CE push slots (start-up line) gate, since a change means the bank or capture routing moved;
    # Mamba state and max_total_num_tokens against U1 are reported only
    ce, mb, mt = {}, {}, {}
    for line in text.splitlines():
        m = PP_CE_RE.match(line)
        if m:
            ce[(int(m[1]), int(m[2]))] = (int(m[3]), None if m[4] == "-" else int(m[4]))
        m = PP_MB_RE.match(line)
        if m:
            mb[(int(m[1]), int(m[2]))] = (float(m[3]), float(m[4]))
        m = PP_MT_RE.match(line)
        if m:
            mt[(int(m[1]), int(m[2]))] = int(m[3])
    if "ce_slot_mib" in proof:
        slots, last = proof["ce_slot_mib"], proof["stages"] - 1
        for w, r in want:
            if (w, r) not in ce:
                bad.append(f"w{w} PP{r}: no 'PP CE push on PP{r}: ... slots x' start-up line")
                continue
            exp = (0 if r == 0 else slots[r - 1], None if r == last else slots[r])
            if ce[(w, r)] != exp:
                bad.append(f"w{w} PP{r}: CE input ring / out slot {ce[(w, r)]} MiB, want {exp} (bank or capture routing moved)")
    cr = {}
    if proof.get("credit") is not None:  # lead 07:44Z: every stage's start-up line reads the row's launch credit (0 = off)
        for line in text.splitlines():
            m = PP_CR_RE.match(line)
            if m:
                cr[(int(m[1]), int(m[2]))] = int(m[3])
        bad += [f"w{w} PP{r}: no 'launch credit' on its CE push start-up line" for w, r in want if (w, r) not in cr]
        bad += [f"w{w} PP{r}: launch credit {cr[(w, r)]}, want {proof['credit']}" for w, r in want
                if (w, r) in cr and cr[(w, r)] != proof["credit"]]
    rep_ = []
    for w, r in want:
        ref = (proof.get("ref_mamba_gb") or {}).get(str(r))
        if ref is not None and mb.get((w, r)) != tuple(ref):
            rep_.append(f"w{w} PP{r}: Mamba conv/ssm {mb.get((w, r))} GB, U1 {tuple(ref)}")
        if proof.get("ref_max_total") is not None and mt.get((w, r)) != proof["ref_max_total"]:
            rep_.append(f"w{w} PP{r}: max_total_num_tokens {mt.get((w, r))}, U1 {proof['ref_max_total']}")
    return not bad, {"weights_gb": {f"w{w}PP{r}": wts[(w, r)] for w, r in want if (w, r) in wts},
                     "kv_gb": {f"w{w}PP{r}": kvs[(w, r)][1] for w, r in want if (w, r) in kvs},
                     "kv_tokens": toks, "kv_dsa": dsa, "credit": sorted(set(cr.values())),
                     "ce_mib": {f"w{w}PP{r}": list(ce[(w, r)]) for w, r in want if (w, r) in ce},
                     "mamba_gb": {f"w{w}PP{r}": list(mb[(w, r)]) for w, r in want if (w, r) in mb},
                     "max_total": sorted(set(mt.values())), "bad": bad, "reported": rep_}

SR_MARGIN, SR_STAGES, SR_TAIL = 2, 8, 64

SR_PP = re.compile(r"\bPP(\d+)\b")

def sr_key(log, line, at=None):
    """'w<j> <rank tag>' of a prefill log line: the worker from <host>_prefill_w<j>.out, the tag from the line's
    '[<date> <time> PP3]' (or '[<date> <time> DP0 PP3 TP0]') prefix; '?' without one. at: the tag is the last one
    before that offset (AutoTuner bars glue several stages' records into one line; window A 207013.445, 12-02)."""
    m = re.search(r"_prefill_w(\d+)\.out$", log)
    tags = list(re.finditer(r"\[\d{4}-\d\d-\d\d \S+ ([^\]]*)\]", line if at is None else line[:at]))
    t = (tags[0] if at is None else tags[-1]) if tags else None
    return f"{'w' + m[1] if m else log} {t[1].strip() if t else '?'}"

def fence_parse(text, pworkers):
    """'FCFILE <log>' / 'FC <log> <line>' text of the prefill logs -> the ranks ('w<j> PP<k>', sr_key) that logged
    FENCE_LINE, each rank's last counters (FENCE_STATS_RE), drain-timeout and backend-warning counts. engaged: every
    rank has the line, no backend warning; wired: every rank's last counters have fenced_segments > 0 (the launch
    stamp reached the sends; k31-pp-tail 02:5xZ: the runtime proof); ok = engaged and wired."""
    logs, seen, stats, timeouts, backend = [], set(), {}, 0, 0
    for line in text.split("\n"):  # "\n" only, as r2_parse
        parts = line.split(" ", 2)
        if parts[0] == "FCFILE" and len(parts) >= 2:
            logs.append(parts[1])
        elif parts[0] == "FC" and len(parts) == 3:
            k = sr_key(parts[1], parts[2]).split()
            key = " ".join(k[:1] + [t for t in k[1:] if SR_PP.fullmatch(t)])
            m = FENCE_STATS_RE.search(parts[2])
            if FENCE_LINE in parts[2]:
                seen.add(key)
            elif m:
                try:
                    stats[key] = {x: int(v) for x, v in ast.literal_eval(m[1]).items()}
                except (ValueError, SyntaxError, TypeError):
                    pass
            elif FENCE_TIMEOUT in parts[2]:
                timeouts += 1
            elif FENCE_BACKEND in parts[2]:
                backend += 1
    want = {f"w{j} PP{k}" for j in range(pworkers) for k in range(SR_STAGES)}
    unwired = sorted(x for x in want if stats.get(x, {}).get("fenced_segments", 0) <= 0)
    engaged = bool(logs) and want <= seen and not backend
    return {"logs": logs, "ranks": len(seen & want), "missing": sorted(want - seen)[:8], "unwired": unwired[:8],
            "fenced_segments": sum(v.get("fenced_segments", 0) for x, v in stats.items() if x in want),
            "drains": sum(v.get("drains", 0) for x, v in stats.items() if x in want),
            "drain_waits": sum(v.get("drain_waits", 0) for x, v in stats.items() if x in want),
            "drain_timeouts": timeouts, "backend_warnings": backend, "engaged": engaged,
            "wired": bool(logs) and not unwired, "ok": engaged and bool(logs) and not unwired}
