#!/usr/bin/env python3
"""i2_read3.py (kroof1 I2, 12-10 05:30Z; = i2_read2.py 161c03fb + arm ref0b): desk reader of the I2 boots, rule I2-ROW-v1
(i2kit/I2-ROW-v1.md). Standard library only. MX4A columns are read by the same PRIMARY / SECOND / VOID rules as NV4 / F8NV4; an MX4A
boot carries no mu (init mu_sha16=-, never compared with --mu-sha16) and must show query qfmt=mx4a at extend and qfmt=fp8 at decode
(form A: prefill MXFP4 q, decode FP8 q x MXFP4 k) on 8/8 ranks, else VOID.
New in i2_read3.py: arm ref0b (REF0 on the REF0-fix tree 63cda50e87; row key REF0B= takes the REF0 null-arm slot). A REF0 boot is
VALID only if the store CHECK shows served_fp8_mismatches=0 at extend AND at a real decode (keys >= 2 x rows; the startup dummy
batch, 8 rows of seqlen 1, does not count) on 8/8 ranks. Log lines are split on \n only; a line whose rank tag is hidden behind a
\r progress bar ("Multi-thread loading shards") takes its tag from the text, else its rank from its layer (PP partition below).

  i2_read3.py boot ARM DIR [--mu-sha16 S]          one boot's validity (i2_launch2.sh runs it after each pull); exit 0 VALID, 1 VOID
  i2_read3.py row OFF1=DIR OFF2=DIR REF0=DIR|REF0B=DIR [NV4-ON1=DIR NV4-ON2=DIR] [F8NV4-ON1=DIR F8NV4-ON2=DIR] [MX4A-ON1=DIR MX4A-ON2=DIR]
                  [--mu-sha16 S] [--flips N]

DIR = one pulled boot (i2_launch.sh state/<wave>/<arm>/results): client/{T1,L,T2,T3}.jsonl (acc_tok_client 95274593 records),
idx-lines.txt (grep -H of the server logs: K31_IDXREF / error lines), counts.txt, environ-<host>.txt. A DIR without client/ is read
as the client dir itself (desk token files of older runs; then no log lines: known-answer dries only, --no-logs).
Answer token = output position 2 (B4: position 1 is whitespace, position 2 the code's leading digits; the count is printed).
Logprob = the chosen token's (temperature 0; differences from the top-1 entry are counted beside).
Reads no prompt text, prints no output text, no token, no answer value: ids, counts and numbers only.
Label: GB300 (LHR), directional for Rubin; pack = needle items (synthetic)."""
import json
import math
import os
import random
import re
import statistics
import sys

PASSES = (("T1", 50), ("L", 64), ("T2", 50), ("T3", 50))
GROUPS = (("cold", ("T1", "L")), ("carried", ("T2", "T3")))
N_ITEMS, RANKS, SEED = 214, 8, 20261210
FORM_OF = {"off1": "", "off2": "", "off3": "", "ref0": "REF0", "nv4on1": "NV4", "nv4on2": "NV4", "f8nv4on1": "F8NV4",
           "f8nv4on2": "F8NV4", "mx4aon1": "MX4A", "mx4aon2": "MX4A", "ref0b": "REF0"}
ROW_BOOT = {"OFF1": "off1", "OFF2": "off2", "REF0": "ref0", "NV4-ON1": "nv4on1", "NV4-ON2": "nv4on2",
            "F8NV4-ON1": "f8nv4on1", "F8NV4-ON2": "f8nv4on2", "MX4A-ON1": "mx4aon1", "MX4A-ON2": "mx4aon2"}
NO_MU = ("REF0", "MX4A")
QFMT = {"MX4A": {"extend": "mx4a", "decode": "fp8"}}  # query format per mode the boot must show (form A)
TAG = re.compile(r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ?([^\]]*)\]")  # searched: the last tag before K31_IDXREF
PP_PARTITION = (12, 12, 12, 12, 12, 12, 11, 10)  # SGLANG_PP_LAYER_PARTITION of i2_node*.sh
ENG = re.compile(r"K31_IDXREF ENGAGED site=(\w+)(.*)$")
CHK = re.compile(r"K31_IDXREF_CHECK site=(\w+)(.*)$")
KV = re.compile(r"(\w+)=(\S+)")
LABEL = "GB300 (LHR), directional for Rubin; pack = needle items (synthetic)"


# ---------------------------------------------------------------- loading
def load_records(d):
    cd = os.path.join(d, "client") if os.path.isdir(os.path.join(d, "client")) else d
    recs, bad, counts = {}, [], {}
    for p, n in PASSES:
        f = os.path.join(cd, p + ".jsonl")
        rows = [json.loads(x) for x in open(f)] if os.path.exists(f) else []
        counts[p] = len(rows)
        for r in rows:
            ok = (r.get("status") == 200 and not r.get("error") and isinstance(r.get("logprobs"), list)
                  and len(r["logprobs"]) >= 2 and None not in r["logprobs"][:2] and isinstance(r.get("tokens"), list)
                  and len(r["tokens"]) >= 2)
            if not ok:
                bad.append(r.get("id"))
            elif r["id"] in recs:
                bad.append(r["id"] + "(twice)")
            else:
                recs[r["id"]] = {"cls": r["cls"], "tok": r["tokens"], "lp": r["logprobs"], "top": r.get("top") or [],
                                 "right": bool(r.get("answer_ok"))}
    return recs, bad, counts


def pp_of_layer(layer):
    hi = 0
    for i, n in enumerate(PP_PARTITION):
        hi += n
        if layer < hi:
            return "PP%d" % i
    return None


def line_rank(raw, kv):
    """The logger tag of the K31_IDXREF line (the last [date time TAG] before it), else the PP stage of its layer."""
    tags = TAG.findall(raw[: raw.find("K31_IDXREF")])
    rank = tags[-1].strip() if tags and tags[-1].strip() else None
    if (rank is None or not re.fullmatch(r"PP\d+", rank)) and kv.get("layer", "").isdigit():
        rank = pp_of_layer(int(kv["layer"])) or rank
    return rank


def load_lines(d):
    p = os.path.join(d, "idx-lines.txt")
    if not os.path.exists(p):
        return None
    eng, chk, untagged, refused = [], [], 0, 0
    for ln in open(p, errors="replace", newline="\n"):  # a \r progress bar is not a line break
        f, _, raw = ln.rstrip("\n").partition(":")
        host = re.sub(r"^server-|\.log$", "", os.path.basename(f))
        refused += "refused" in raw
        e, c = ENG.search(raw), CHK.search(raw)
        if not (e or c):
            continue
        kv = dict(KV.findall((e or c).group(2)))
        rank = line_rank(raw, kv)
        untagged += rank is None
        key = rank or host + "?"
        if e:
            eng.append((key, host, e.group(1), kv))
        else:
            chk.append((key, host, c.group(1), kv))
    return eng, chk, untagged, refused


def ref0_store_rows(chk):
    """REF0 store CHECK lines: extend, real decode (keys >= 2 x rows), dummy-shaped decode (not counted)."""
    st = [r for r in chk if r[2] == "store"]
    ext = [r for r in st if r[3].get("mode") == "extend"]
    dec = [r for r in st if r[3].get("mode") == "decode"]
    real = [r for r in dec if int(r[3].get("keys", 0)) >= 2 * max(1, int(r[3].get("rows", 0)))]
    return ext, real, [r for r in dec if r not in real]


def nrank(rows, untagged):
    if untagged:  # untagged lines: count per host, 4 processes each
        hosts = {}
        for r in rows:
            hosts[r[1]] = hosts.get(r[1], 0) + 1
        return sum(min(4, v) for v in hosts.values())
    return len({r[0] for r in rows})


# ---------------------------------------------------------------- one boot's validity (row: V)
def boot_validity(arm, d, mu_sha16=None, no_logs=False):
    """(valid, reasons, notes, recs)."""
    form = FORM_OF[arm]
    recs, bad, counts = load_records(d)
    why, notes = [], []
    if len(recs) != N_ITEMS or bad or any(counts[p] != n for p, n in PASSES):
        why.append("records %d/%d with logprobs (per pass %s, bad %d)" % (
            len(recs), N_ITEMS, "/".join("%s %d" % (p, counts[p]) for p, _ in PASSES), len(bad)))
    notes.append("records %d/%d with logprobs" % (len(recs), N_ITEMS))
    if no_logs:
        notes.append("log lines not read (--no-logs: known-answer dry only)")
        return not why, why, notes, recs
    got = load_lines(d)
    cnt = os.path.join(d, "counts.txt")
    logs = [x.split() for x in open(cnt)] if os.path.exists(cnt) else []
    nlog = sum(1 for x in logs if len(x) >= 3 and x[2].startswith("lines=") and int(x[2][6:]) > 0)
    if got is None or nlog != 2:
        why.append("server log lines not readable (idx-lines.txt %s, server logs with lines %d/2)" % (
            "present" if got is not None else "absent", nlog))
        return False, why, notes, recs
    eng, chk, untagged, refused = got
    tb = sum(int(x[1][11:]) for x in logs if len(x) >= 2 and x[1].startswith("tracebacks="))
    env = " ".join(open(os.path.join(d, f)).read() for f in sorted(os.listdir(d)) if f.startswith("environ-"))
    notes.append("tracebacks %d, 'refused' lines %d" % (tb, refused))
    if not form:
        if eng or chk:
            why.append("OFF boot has %d K31_IDXREF lines" % (len(eng) + len(chk)))
        if "SGLANG_K31_IDXREF=" in env:
            why.append("OFF boot environ holds SGLANG_K31_IDXREF")
        notes.append("IDXREF lines 0" if not (eng or chk) else "IDXREF lines %d" % (len(eng) + len(chk)))
        return not why, why, notes, recs
    for site in ("init", "query", "store", "logits"):
        rows = [r for r in eng if r[2] == site]
        if nrank(rows, untagged) != RANKS:
            why.append("ENGAGED %s on %d/%d ranks" % (site, nrank(rows, untagged), RANKS))
    forms = sorted({r[3].get("form") for r in eng if r[2] == "init"})
    if forms != [form]:
        why.append("init form %s, want %s" % (forms, form))
    if any(r[3].get("decode") != "1" for r in eng if r[2] == "init"):
        why.append("init decode != 1")
    mus = sorted({r[3].get("mu_sha16") for r in eng if r[2] == "init"})
    if mu_sha16 and form not in NO_MU and mus != [mu_sha16]:
        why.append("init mu_sha16 %s, want %s" % (mus, mu_sha16))
    if form == "MX4A" and mus != ["-"]:
        why.append("MX4A init mu_sha16 %s, want - (no mu)" % mus)
    for mode, qf in sorted(QFMT.get(form, {}).items()):
        rows = [r for r in eng if r[2] == "query" and r[3].get("mode") == mode and r[3].get("qfmt") == qf]
        if nrank(rows, untagged) != RANKS:
            why.append("query qfmt=%s at %s on %d/%d ranks" % (qf, mode, nrank(rows, untagged), RANKS))
    for site in ("query", "store", "logits"):
        rows = [r for r in chk if r[2] == site]
        if nrank(rows, untagged) != RANKS:
            why.append("CHECK %s on %d/%d ranks" % (site, nrank(rows, untagged), RANKS))
    nbad = sum(r[3].get("ok") != "1" for r in chk)
    if nbad:
        why.append("%d CHECK lines with ok!=1" % nbad)
    if form == "REF0":
        ext, real, dummy = ref0_store_rows(chk)
        for mode, rows in (("extend", ext), ("real decode", real)):
            zero = [r for r in rows if r[3].get("served_fp8_mismatches") == "0"]
            if nrank(zero, untagged) != RANKS or len(zero) != len(rows):
                why.append("REF0 store %s: served_fp8_mismatches=0 on %d/%d ranks (%d lines, values %s)" % (
                    mode, nrank(zero, untagged), RANKS, len(rows), sorted({r[3].get("served_fp8_mismatches") for r in rows})))
        notes.append("REF0 store served_fp8_mismatches extend %s, real decode %s, dummy-shaped decode lines %d (not counted)" % (
            sorted({r[3].get("served_fp8_mismatches") for r in ext}), sorted({r[3].get("served_fp8_mismatches") for r in real}),
            len(dummy)))
    dec = [r for r in eng if r[3].get("mode") == "decode"]
    notes.append("form %s, ENGAGED lines %d (decode-mode on %d ranks), CHECK lines %d all ok=1: %s" % (
        form, len(eng), nrank(dec, untagged), len(chk), "yes" if not nbad and chk else "no"))
    tk = [r for r in chk if r[2] == "topk"]
    lg = [r for r in chk if r[2] == "logits"]
    if tk and lg:
        notes.append("served_rel max %.3e, top-k overlap_mean min %.6f (form vs served, beside)" % (
            max(float(r[3].get("served_rel", "nan")) for r in lg), min(float(r[3].get("overlap_mean", "nan")) for r in tk)))
    return not why, why, notes, recs


# ---------------------------------------------------------------- per-item numbers
def fd(a, b):
    """first generated position 1..64 whose tokens differ; 65 when all 64 match."""
    for k in range(min(len(a), len(b), 64)):
        if a[k] != b[k]:
            return k + 1
    return 65


def q(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))] if s else float("nan")


def signflip_p(vals, stat, flips):
    """one-sided sign-flip permutation p of stat(vals) > 0, seed SEED, (1 + hits) / (1 + flips)."""
    obs, rnd, n, hits = stat(vals), random.Random(SEED), len(vals), 0
    mags = [abs(x) for x in vals]
    for _ in range(flips):
        b = rnd.getrandbits(n)
        if stat([m if (b >> k) & 1 else -m for k, m in enumerate(mags)]) >= obs:
            hits += 1
    return (1 + hits) / (1 + flips)


def i2f1(X, O1, O2, ids, flips):
    """the design's I2-F1 P1-P4 for boot X against OFF1, floor pair F = OFF2 vs OFF1, on one group."""
    rX, r1, r2 = (sum(B[i]["right"] for i in ids) for B in (X, O1, O2))
    p1 = rX >= r1 - 1 and rX >= r2 - 1
    delta = [math.log2(fd(O2[i]["tok"], O1[i]["tok"])) - math.log2(fd(X[i]["tok"], O1[i]["tok"])) for i in ids]
    d1x = [abs(X[i]["lp"][0] - O1[i]["lp"][0]) for i in ids]
    d1f = [abs(O2[i]["lp"][0] - O1[i]["lp"][0]) for i in ids]
    rho = [math.log((a + 1e-4) / (b + 1e-4)) for a, b in zip(d1x, d1f)]
    md, mr = statistics.mean(delta), statistics.median(rho)
    p2p = signflip_p(delta, statistics.mean, flips) if md > 0.5 else None
    p3p = signflip_p(rho, statistics.median, flips) if mr > math.log(2) else None
    p2 = not (md > 0.5 and p2p < 0.01)
    p3 = not (mr > math.log(2) and p3p < 0.01)
    tail = sum(a > max(d1f) for a in d1x)
    p4 = tail <= 3
    words = "P1 %s (right X/OFF1/OFF2 %d/%d/%d); P2 %s (mean delta %+.3f, p %s); P3 %s (median rho %+.3f, p %s); P4 %s (%d items " \
            "with d1 > floor max %.4f)" % ("pass" if p1 else "FAIL", rX, r1, r2, "pass" if p2 else "FAIL", md,
                                           "%.5f" % p2p if p2p is not None else "- (mean <= 0.5)", "pass" if p3 else "FAIL", mr,
                                           "%.5f" % p3p if p3p is not None else "- (median <= ln 2)", "pass" if p4 else "FAIL",
                                           tail, max(d1f))
    return p1 and p2 and p3 and p4, words


def moved(X, O1, O2, i):
    a, b, x = O1[i]["lp"][1], O2[i]["lp"][1], X[i]["lp"][1]
    return min(abs(x - a), abs(x - b)) > 2 * abs(a - b) + 0.01


def beside(name, X, O1, O2, gids, out, flips):
    """numbers only: identical-64 shares, first divergence, d1 / d2 distributions, I2-F1 P1-P4."""
    allp = True
    for g, ids in gids:
        n = len(ids)
        for ref, R in (("OFF1", O1), ("OFF2", O2)):
            f = [fd(X[i]["tok"], R[i]["tok"]) for i in ids]
            dv = sorted(x for x in f if x <= 64)
            d1 = [abs(X[i]["lp"][0] - R[i]["lp"][0]) for i in ids]
            d2 = [abs(X[i]["lp"][1] - R[i]["lp"][1]) for i in ids]
            out.append("  %-9s %-7s vs %s: identical-64 %d/%d (%.1f %%); first divergence min/p50 %s; d1 p50/p99/max %.4f/%.4f/%.4f; "
                       "d2 p50/p99/max %.4f/%.4f/%.4f" % (name, g, ref, n - len(dv), n, 100.0 * (n - len(dv)) / n,
                                                          "%d/%d" % (dv[0], dv[len(dv) // 2]) if dv else "-/-", q(d1, .5), q(d1, .99),
                                                          max(d1), q(d2, .5), q(d2, .99), max(d2)))
        ok, words = i2f1(X, O1, O2, ids, flips)
        allp = allp and ok
        out.append("  %-9s %-7s I2-F1 %s: %s" % (name, g, "PASS" if ok else "FAIL", words))
    out.append("  %-9s I2-F1 (beside, not the verdict): %s" % (name, "PASS in both groups" if allp else "FAIL"))


# ---------------------------------------------------------------- main
def main():
    a = sys.argv[1:]
    opt = {}
    for k in ("--mu-sha16", "--flips"):
        if k in a:
            j = a.index(k)
            opt[k] = a[j + 1]
            del a[j:j + 2]
    no_logs = "--no-logs" in a
    a = [x for x in a if x != "--no-logs"]
    mu = opt.get("--mu-sha16")
    flips = int(opt.get("--flips", 100000))
    if a[:1] == ["boot"] and len(a) == 3 and a[1] in FORM_OF:
        ok, why, notes, _ = boot_validity(a[1], a[2], mu, no_logs)
        print("BOOT %s %s: %s%s" % (a[1], "VALID" if ok else "VOID", "; ".join(notes), "" if ok else " | VOID: " + "; ".join(why)))
        return 0 if ok else 1
    if a[:1] != ["row"]:
        print(__doc__)
        return 2
    dirs = dict(x.split("=", 1) for x in a[1:])
    if "REF0B" in dirs:  # the fixed-tree REF0 boot takes the REF0 null-arm slot
        assert "REF0" not in dirs, "give REF0= or REF0B=, not both"
        dirs["REF0"] = dirs.pop("REF0B")
        ROW_BOOT["REF0"] = "ref0b"
    assert set(dirs) <= set(ROW_BOOT) and {"OFF1", "OFF2", "REF0"} <= set(dirs), sorted(dirs)
    print("I2-ROW-v1 read: %s." % LABEL)
    print("boots: %s; flips %d, seed %d; mu_sha16 %s" % (", ".join("%s=%s" % (k, dirs[k]) for k in ROW_BOOT if k in dirs), flips,
                                                        SEED, mu or "(not checked)"))
    B, V = {}, {}
    for k in ROW_BOOT:
        if k in dirs:
            ok, why, notes, recs = boot_validity(ROW_BOOT[k], dirs[k], mu, no_logs)
            B[k], V[k] = recs, why
            print("V %-9s %s: %s%s" % (k, "VALID" if ok else "VOID", "; ".join(notes), "" if ok else " | " + "; ".join(why)))
    O1, O2 = B["OFF1"], B["OFF2"]
    base_void = [k for k in ("OFF1", "OFF2") if V[k]]
    if base_void:
        print("ROW VOID: %s not valid; nothing is read against them" % "/".join(base_void))
        print("I2 VERDICT: VOID (OFF boot not valid)")
        return 1
    ids = sorted(O1)
    gids = [(g, [i for i in ids if O1[i]["cls"] in cl]) for g, cl in GROUPS]
    for k in B:
        if k not in ("OFF1", "OFF2") and not V[k] and sorted(B[k]) != ids:
            V[k] = ["item ids differ from OFF1"]
    f = {i: abs(O1[i]["lp"][1] - O2[i]["lp"][1]) for i in ids}
    r1, r2 = sum(O1[i]["right"] for i in ids), sum(O2[i]["right"] for i in ids)
    print("floor OFF2 vs OFF1: f = |answer-token logprob| difference p50/p99/max %.4f/%.4f/%.4f; right OFF1 %d, OFF2 %d of %d; "
          "groups %s" % (q(list(f.values()), .5), q(list(f.values()), .99), max(f.values()), r1, r2, len(ids),
                         ", ".join("%s %d" % (g, len(x)) for g, x in gids)))
    for k in B:
        if not V[k]:
            R = B[k]
            dig = sum(R[i]["tok"][0].strip() == "" and R[i]["tok"][1].strip()[:1].isdigit() for i in ids)
            top = sum(len(R[i]["top"]) > 1 and bool(R[i]["top"][1]) and abs(R[i]["top"][1][1] - R[i]["lp"][1]) > 1e-6 for i in ids)
            print("tokens %-9s: position 1 whitespace and position 2 digit-led in %d/%d; position-2 chosen vs top-1 logprob differ by > 1e-6 in %d" % (
                k, dig, len(ids), top))
    out = []
    # REF0: the hook's own null arm
    ref_void = list(V["REF0"])
    if not ref_void:
        X = B["REF0"]
        mv = [i for i in ids if moved(X, O1, O2, i)]
        ch = [i for i in ids if X[i]["right"] != O1[i]["right"]]
        print("REF0: moved %d (%s), answer changed vs OFF1 %d (%s)" % (len(mv), " ".join(mv[:12]) or "-", len(ch), " ".join(ch[:12]) or "-"))
        if mv or ch:
            ref_void.append("REF0 moves %d items / changes %d answers vs OFF1 (the hook itself moves tokens)" % (len(mv), len(ch)))
        beside("REF0", X, O1, O2, gids, out, flips)
    print("REF0 %s" % ("VALID null arm" if not ref_void else "VOID: " + "; ".join(ref_void)))
    verdicts = []
    for form in ("NV4", "F8NV4", "MX4A"):
        k1, k2 = form + "-ON1", form + "-ON2"
        have = [k for k in (k1, k2) if k in B]
        if not have:
            continue
        void = [k + ": " + "; ".join(V[k]) for k in have if V[k]]
        miss = [k for k in (k1, k2) if k not in B]
        mvs = {}
        for k in have:
            if not V[k]:
                X = B[k]
                mvs[k] = [i for i in ids if moved(X, O1, O2, i)]
                drop = r1 - sum(X[i]["right"] for i in ids)
                gtxt = ", ".join("%s %+d" % (g, sum(O1[i]["right"] for i in x) - sum(X[i]["right"] for i in x)) for g, x in gids)
                chg = [i for i in mvs[k] if X[i]["right"] != O1[i]["right"]]
                print("%s: moved %d (%s); moved with answer changed vs OFF1 %d (%s); right %d, drop vs OFF1 %+d (%s)" % (
                    k, len(mvs[k]), " ".join(mvs[k][:12]) or "-", len(chg), " ".join(chg) or "-", r1 - drop, drop, gtxt))
                beside(k, X, O1, O2, gids, out, flips)
        if void or miss:
            word = "VOID (%s)" % " | ".join(void) if void else "INCOMPLETE (%s not read)" % "/".join(miss)
            print("PRIMARY %-5s: %s" % (form, word))
            print("SECOND  %-5s: %s" % (form, word))
            verdicts.append((form, word.split()[0]))
            continue
        X1, X2 = B[k1], B[k2]
        both = [i for i in mvs[k1] if i in mvs[k2]]
        chg = sorted({i for k in (k1, k2) for i in mvs[k] if B[k][i]["right"] != O1[i]["right"]})
        bar = max(1, abs(r1 - r2))
        drops = {k: r1 - sum(B[k][i]["right"] for i in ids) for k in (k1, k2)}
        fa, fb, fc = bool(both), bool(chg), any(v > bar for v in drops.values())
        prim = "FAIL" if (fa or fb or fc) else "PASS"
        why = "(a) moved in both ON boots %d%s; (b) moved items with answer changed %d%s; (c) drop vs OFF1 %s, bar max(1, |OFF1-OFF2|) = %d" % (
            len(both), " (" + " ".join(both) + ")" if both else "", len(chg), " (" + " ".join(chg) + ")" if chg else "",
            "/".join("%+d" % drops[k] for k in (k1, k2)), bar)
        sec_g = []
        for g, x in gids:
            nb, allow = sum(i in x for i in both), math.ceil(len(x) / 100)
            sec_g.append((g, nb, allow))
        sfail = fb or any(nb > al for _, nb, al in sec_g) or any(v > 1 for v in drops.values())
        if ref_void:
            print("PRIMARY %-5s: numbers only, REF0 VOID (rule would read %s): %s" % (form, prim, why))
            verdicts.append((form, "NUMBERS-ONLY"))
        else:
            print("PRIMARY %-5s: %s: %s" % (form, prim, why))
            verdicts.append((form, prim))
        print("SECOND  %-5s (allowance ceil(n/100) per group; reported, not the verdict): %s: moved+answer changed %d; both-moved per "
              "group %s; drop vs OFF1 %s (> 1 fails)" % (form, "FAIL" if sfail else "PASS", len(chg),
                                                         ", ".join("%s %d/%d" % s for s in sec_g),
                                                         "/".join("%+d" % drops[k] for k in (k1, k2))))
    print("BESIDE (numbers only; X vs OFF1 and vs OFF2 per group; I2-F1 P1-P4 against OFF1 with floor OFF2 vs OFF1):")
    print("\n".join(out))
    print("EXPECT (row): NV4 and F8NV4 PASS the primary (MX4A: read by the same rule). KILL: REF0 VOID stops wave 2 for a fix in place.")
    if ref_void:
        print("I2 VERDICT: REF0 VOID -> KILL (wave 2 stops; forms numbers only)")
    else:
        print("I2 VERDICT: REF0 valid; %s" % (", ".join("%s %s" % v for v in verdicts) or "no form boots read yet"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
