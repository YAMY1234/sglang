#!/usr/bin/env python3
"""holdchk.py NODE [--owner OWNER] [--rundir DIR] [--file F] [--now EPOCH] [--steps 'id|name,...'] (TOOLS18, AUDIT32 F8)

May a hand launch use NODE now? Run by hec1/bin/onnode.sh and hec1/bin/hsrun (login node, one shot) before they start
anything; prints one line per finding and exits 0 = go, 7 = REFUSED. Two checks:
1. Holds. BACKFILL writes every hold it honours, resolved to nodes, to $Y/sched/holds.<cluster>.tsv in each cycle's
   snapshot call (<= 60 s behind queue/holds.tsv; the last row per CLAIM[/NODE] wins, lapsed holds are left out, exactly
   as BACKFILL places). A *scored* hold (owner F13*, or 'scored' in the reason) that is in force now (no --from, or past
   its --from) REFUSES unless OWNER names its owner. Before a --from window: WARN only (BACKFILL places only items that
   end by then; a hand run must too). Other holds: WARN only.
2. Live steps. A Slurm step on NODE named f13-*, f13c-*, f13d-* (scored hours, B1 parity, their helpers) REFUSES unless
   OWNER is that F13 owner (f13-* accepts any F13* owner).
OWNER = --owner, else $ONNODE_HOLD_OWNER, else implied by --rundir: a run dir under $Y/<owner>/ (f13d/onnode/...) is the
owner's own launch, so F13C / F13D launchers need no flag. Give an owner only when you are that owner.
A missing or stale export (> 15 min: BACKFILL down) and a failed squeue are WARNs: the check fails open, and says so.
Exit codes other than 0 and 7 mean the checker itself broke; onnode.sh then WARNs and launches."""
import os
import re
import subprocess
import sys
import time

Y = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis"
STALE_S = 900
STEP = re.compile(r"^(f13[a-z]?)-", re.I)
os.environ["TZ"] = "America/Los_Angeles"
time.tzset()


def hm(t):
    return time.strftime("%H:%M", time.localtime(t))


def main():
    a = sys.argv[1:]

    def opt(k):
        if k in a:
            i = a.index(k)
            v = a[i + 1] if i + 1 < len(a) else ""
            del a[i:i + 2]
            return v
        return None
    owner = opt("--owner")
    rundir = opt("--rundir") or ""
    f = opt("--file")
    now = float(opt("--now") or time.time())
    steps = opt("--steps")
    if not a:
        print("usage: holdchk.py NODE [--owner OWNER] [--rundir DIR] [--file F] [--now EPOCH] [--steps 'id|name,...']")
        return 2
    node = a[0]
    owner = (owner or os.environ.get("ONNODE_HOLD_OWNER") or "").strip()
    how = "given"
    if not owner and rundir.startswith(Y + "/"):
        owner, how = rundir[len(Y) + 1:].split("/", 1)[0], "run dir"
    cluster = "hecate" if node.startswith("hecate") else "rhea"
    f = f or "%s/sched/holds.%s.tsv" % (Y, cluster)
    refuse, warn = [], []
    try:
        text = open(f).read()
    except OSError as e:
        text = ""
        warn.append("no hold export %s (%s): holds not checked" % (f, e.strerror))
    m = re.search(r"^# exported (\d+)", text, re.M)
    if text and (not m or now - int(m[1]) > STALE_S):
        warn.append("hold export %s is %s old (BACKFILL down?): holds written since then are not seen" % (
            f, "%d s" % (now - int(m[1])) if m else "undated"))
    up = owner.upper()
    for ln in text.splitlines():
        p = ln.split("\t")
        if ln.startswith("#") or len(p) < 8 or p[0] != node:
            continue
        nd, claim, own, scored, frm, until, kind, reason = p[:8]
        frm, until = int(frm), int(until)
        if now > until:
            continue
        where = "%s/%s" % (claim, nd)
        if scored == "1" and now >= frm:
            if up and up == own.upper():
                warn.append("scored hold %s by %s until %s PT: owner %s (%s) launches" % (where, own, hm(until), owner, how))
            else:
                refuse.append("scored hold %s by %s until %s PT (%s): %s" % (where, own, hm(until), kind, reason[:120]))
        elif scored == "1":
            warn.append("scored reservation %s by %s from %s to %s PT: a run here must end before %s PT" % (
                where, own, hm(frm), hm(until), hm(frm)))
        else:
            warn.append("hold %s by %s until %s PT (%s): %s" % (where, own, hm(until), kind, reason[:100]))
    if steps is not None:
        rows = [x for x in steps.split(",") if x]
    else:
        try:
            r = subprocess.run(["squeue", "-h", "-s", "-w", node, "-o", "%i|%j"], capture_output=True, text=True,
                               timeout=30)
            rows = r.stdout.split()
            if r.returncode:
                warn.append("squeue rc %d: live F13 steps not checked (%s)" % (r.returncode, r.stderr.strip()[:100]))
        except (OSError, subprocess.SubprocessError) as e:
            rows = []
            warn.append("squeue failed: live F13 steps not checked (%s)" % e)
    for ln in rows:
        sid, _, name = ln.partition("|")
        s = STEP.match(name)
        if not s:
            continue
        fam = s[1].upper()
        if up.startswith("F13") and (fam == "F13" or up == fam):
            warn.append("live step %s %s on %s: owner %s (%s) launches" % (sid, name, node, owner, how))
        else:
            refuse.append("live step %s %s on %s (scored-hour family %s)" % (sid, name, node, fam))
    for w in warn:
        print("HOLDCHK WARN %s: %s" % (node, w))
    if refuse:
        for x in refuse:
            print("HOLD-REFUSED %s: %s" % (node, x))
        print("HOLD-REFUSED %s: nothing started. Wait for the hold to end, or ask its owner; pass --hold-owner OWNER "
              "(hsrun: ONNODE_HOLD_OWNER=OWNER) only if you are that owner." % node)
        return 7
    print("HOLDCHK OK %s%s" % (node, " (owner %s, %s)" % (owner, how) if owner else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
