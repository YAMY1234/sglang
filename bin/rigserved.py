#!/usr/bin/env python3
"""rigserved.py (TOOLS20 12-17, lead AUDIT35 F4): the standard line that names a rig's served arm.

Every rig (microbenchmark comparing arms / tactics / forms) prints, once, before its results:
    RIG_SERVED arm=<label> form=<what the served stack runs, with its source>
e.g. "RIG_SERVED arm=S4 form=SGLANG_GDN3_OUT_TACTIC=S4 as served by M13 stk45 (topx/items/stk45p.env)".
<label> is exactly the arm label the rig prints in its result rows; "arm=none" when no arm is the served form.

  python3 bin/rigserved.py ARM "FORM"          print the line (shell rigs: mb.sh, rig.sh)
  from rigserved import served; served(ARM, FORM)   same, from Python (sys.path.insert(0, "$Y/bin"))
  python3 bin/rigserved.py check FILE ...      per file: the RIG_SERVED line, or MISSING / MULTIPLE (exit 1)
"""
import re
import sys

LINE = re.compile(r"^RIG_SERVED arm=(\S+) form=(.+)$", re.M)


def line(arm, form):
    arm, form = str(arm).strip(), " ".join(str(form).split())
    if not arm or " " in arm or not form:
        raise ValueError("rigserved: arm must be one token and form non-empty (arm=%r form=%r)" % (arm, form))
    return "RIG_SERVED arm=%s form=%s" % (arm, form)


def served(arm, form, file=None):
    print(line(arm, form), file=file or sys.stdout, flush=True)


def check(paths):
    bad = 0
    for p in paths:
        try:
            got = LINE.findall(open(p, errors="replace").read())
        except OSError as e:
            got, bad = None, bad + 1
            print("%s: unreadable (%s)" % (p, e.strerror))
            continue
        if len({g for g in got}) == 1:
            print("%s: served arm=%s form=%s" % (p, got[0][0], got[0][1][:160]))
        else:
            bad += 1
            print("%s: %s" % (p, "MISSING RIG_SERVED line" if not got else "MULTIPLE RIG_SERVED lines %s" % [g[0] for g in got]))
    return 1 if bad else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["check"]:
        sys.exit(check(a[1:]))
    if len(a) != 2:
        sys.exit(__doc__)
    served(a[0], a[1])
