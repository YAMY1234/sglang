#!/usr/bin/env python3
"""PUB1 r1 readout (stdlib): pubrig.txt ARM / FUZZ lines -> per-arm median over passes of us/site (max rank), delta vs
SERVED, the pre-registered call (pub1/README.md s3). usage: r1read.py PUBRIG_TXT"""
import re
import statistics as stx
import sys

txt = open(sys.argv[1]).read()
arms, bad, fuzz = {}, [], []
for m in re.finditer(r"^ARM (\d+) pass (\d+) (.{40}) us/site med\(max rank\) ([\d.]+) med\(min rank\) ([\d.]+) "
                     r"range [\d.]+\.\.[\d.]+ err (\d+) bad (-?\d+)", txt, re.M):
    a, tag = int(m.group(1)), m.group(3).strip()
    arms.setdefault(a, [tag, [], []])
    arms[a][1].append(float(m.group(4)))
    arms[a][2].append(float(m.group(5)))
    if int(m.group(6)) or int(m.group(7)):
        bad.append((a, tag, m.group(6), m.group(7)))
for m in re.finditer(r"^FUZZ seed (\d+) ARM (\d+) .* err (\d+) bad (-?\d+)", txt, re.M):
    fuzz.append((int(m.group(2)), int(m.group(3)), int(m.group(4))))
if not arms:
    print("NO ARM LINES" + (" (BUILD_FAIL?)" if "BUILD" in txt else ""))
    sys.exit(3)
med = {a: stx.median(v[1]) for a, v in arms.items()}
ref = med.get(1)
print("arm | tag | us/site med(max) per pass | median | delta vs SERVED | med(min rank)")
for a in sorted(arms):
    tag, mx, mn = arms[a]
    d = med[a] - ref if ref is not None else float("nan")
    print(f"  {a} | {tag:38s} | {' '.join(f'{x:.3f}' for x in mx)} | {med[a]:.3f} | {d:+.3f} | {stx.median(mn):.3f}")
fbad = [f for f in fuzz if f[1] or f[2]]
print(f"bitwise: arm lines with err/bad {len(bad)} {bad[:4]}; fuzz runs {len(fuzz)}, with err/bad {len(fbad)} {fbad[:4]}")
spread = max(max(v[1]) - min(v[1]) for v in arms.values())
print(f"pass-to-pass spread max {spread:.3f} us/site (noise floor of this rig run)")
if bad or fbad or ref is None:
    print("CALL void: bitwise / err failure or no SERVED arm")
    sys.exit(0)
v4 = {a: med[a] - ref for a in (3, 4, 5, 6) if a in med}
best = min(v4, key=v4.get)
b = v4[best]
if b > -0.15:
    call = f"KILL: best v4 arm {best} ({arms[best][0]}) {b:+.3f} > -0.15 us/site -> park the store-form lever (two prices)"
elif b <= -0.25:
    call = (f"GO: best v4 arm {best} ({arms[best][0]}) {b:+.3f} <= -0.25 us/site -> in-kernel build; price "
            f"{b * 46 * 0.65 / 1000:+.4f} ms/step at carry 0.65")
else:
    call = f"BETWEEN: best v4 arm {best} {b:+.3f} in (-0.25, -0.15]: repeat the rig (fresh boot) before building"
print(f"CALL {call}")
