#!/usr/bin/env python3
"""sasscmp.py LIB OUT.tsv (TOOLS26, in a CUDA container on a gpool cpu step): per-kernel SASS fingerprint of LIB.
Streams `cuobjdump -sass LIB`; for each `Function : NAME` block keeps only the instruction text (no /*addr*/ prefix,
no /* 0x... */ encodings, no fatbin headers / identifiers / module ids) and writes 'arch<TAB>name<TAB>md5<TAB>n_instr'
rows, sorted, to OUT.tsv. Prints SASSCMP funcs N instr N all <md5 of OUT.tsv> plus one md5 per arch, so two builds
compare with a few lines of text; diff the two OUT.tsv files only when the totals differ."""
import collections
import hashlib
import re
import subprocess
import sys

lib, out = sys.argv[1], sys.argv[2]
INS = re.compile(r"^\s*/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;")
p = subprocess.Popen(["cuobjdump", "-sass", lib], stdout=subprocess.PIPE, text=True, errors="replace", bufsize=1 << 20)
rows, arch, name, h, n = [], "?", None, None, 0


def close():
    if name is not None:
        rows.append("%s\t%s\t%s\t%d" % (arch, name, h.hexdigest(), n))


for line in p.stdout:
    s = line.strip()
    if s.startswith("arch = "):
        arch = s[7:]
    elif s.startswith("Function : "):
        close()
        name, h, n = s[11:], hashlib.md5(), 0
    elif name is not None:
        m = INS.match(line)
        if m:
            h.update(re.sub(r"\s+", " ", m.group(1)).encode() + b"\n")
            n += 1
close()
rc = p.wait()
rows.sort()
body = "".join(r + "\n" for r in rows)
open(out, "w").write(body)
per = collections.defaultdict(hashlib.md5)
for r in rows:
    per[r.split("\t")[0]].update((r + "\n").encode())
print("SASSCMP rc %d funcs %d instr %d all %s" % (rc, len(rows), sum(int(r.split("\t")[3]) for r in rows),
                                                  hashlib.md5(body.encode()).hexdigest()))
for a in sorted(per):
    print("SASSCMP arch %s funcs %d md5 %s" % (a, sum(1 for r in rows if r.startswith(a + "\t")), per[a].hexdigest()))
sys.exit(0 if rc == 0 and rows else 1)
