"""islpair.py A.log B.log A.results.jsonl B.results.jsonl (TOPX7 12-17): per-ISL 2-boot slot-swapped pair for tp4mb runs with
several MB_ISL values (ISL outer loop, reps inner). Decode block lines (Q38_AB_BLOCK bs=1, all 4 ranks, keyed by
the global round index r0) are cut into requests at lines whose r0 is not a 40-round block start (a request opens 5 rounds before
such a line); request segments are matched in order to the results.jsonl 'pass' records by length = verify_ct (+-4), skipping
warmup / Kineto requests.
Per ISL: per-arm median of block means per boot, then pairread's ON = A[0], A[2], B[1] / OFF = A[1], B[0], B[2] math."""
import datetime as dt
import json
import re
import statistics as st
import sys

PAT = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) TP(\d+)[^\]]*\].*Q38_AB_BLOCK arm=(\d+) bs=(\d+) rounds=(\d+) ms=([\d.]+) blk=(\d+) r0=(\d+)")


def boot(log, res):
    passes = [json.loads(l) for l in open(res) if l.startswith('{')]
    passes = [p for p in passes if p.get('kind') == 'pass']
    seg = {}
    for l in open(log, errors='replace'):
        m = PAT.search(l)
        if not m or m[4] != '1':
            continue
        seg.setdefault(int(m[8]), (int(m[3]), int(m[5]), []))[2].append(float(m[6]))
    lines = [(r0, arm, rounds, ms4) for r0, (arm, rounds, ms4) in seg.items()]
    # request boundaries: a line whose r0 is not a block start (r0 % 40 != 0) opens a new request 5 rounds after its start
    lines = sorted(lines)
    bnd = sorted({r0 - 5 for r0, *_ in lines if r0 % 40 != 0})
    # walk: pass k spans [s_k, s_k + verify_ct_k); the next start snaps to a detected boundary within 4 rounds (some request
    # starts fall on a block start and leave no mark). s_0 = the first boundary b with b + verify_ct_0 also a boundary.
    near = lambda x: min(bnd, key=lambda b: abs(b - x)) if bnd else x
    v0 = passes[0].get('verify_ct', 0) if passes else 0
    s0 = next((b for b in bnd if abs(near(b + v0) - (b + v0)) <= 4), None)
    out, bad, used, cur = {}, 0, [], s0
    for p in passes:
        if cur is None:
            bad += 1
            continue
        e = cur + p.get('verify_ct', 0)
        nb = near(e)
        nxt = nb if abs(nb - e) <= 4 else e + 1
        lo, hi = cur, nxt
        cur = nxt
        used.append((p['isl'], p.get('rep', 0), lo, hi))
        if p.get('rep', 0) == 0:  # rep 0 = warmup at each ISL
            continue
        for r0, arm, rounds, ms4 in lines:
            if lo <= r0 < hi and len(ms4) == 4 and rounds >= 10:
                out.setdefault(p['isl'], {}).setdefault(arm, []).append(sum(ms4) / 4)
    print(f'{log.split("/")[-1]}: {len(passes)} passes, {len(bnd)} boundaries, matched {len(used)}, unmatched {bad}')
    return {isl: {a: st.median(v) for a, v in arms.items()} for isl, arms in out.items()}, \
           {isl: {a: len(v) for a, v in arms.items()} for isl, arms in out.items()}


A, nA = boot(sys.argv[1], sys.argv[3])
B, nB = boot(sys.argv[2], sys.argv[4])
for isl in sorted(set(A) & set(B)):
    a, b = A[isl], B[isl]
    if not ({0, 1, 2} <= set(a) and {0, 1, 2} <= set(b)):
        print(isl, 'missing arms', nA[isl], nB[isl])
        continue
    dA = (a[0] + a[2]) / 2 - a[1]
    dB = b[1] - (b[0] + b[2]) / 2
    on = st.mean([a[0], a[2], b[1]])
    off = st.mean([a[1], b[0], b[2]])
    print(f'ISL {isl}: ON {on:.4f} OFF {off:.4f} | ON-OFF A {dA:+.4f} B {dB:+.4f} pooled {(dA + dB) / 2:+.4f} | blocks A {nA[isl]} B {nB[isl]}')
