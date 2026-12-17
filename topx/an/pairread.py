"""pairread.py A.log B.log: 2-boot slot-swapped pair [ON,OFF,ON] / [OFF,ON,OFF]; levels = mean of per-arm medians (TOPX5 form)."""
import re, statistics as st, sys
PAT = re.compile(r"TP(\d+)[^\]]*\].*Q38_AB_BLOCK arm=(\d+) bs=(\d+) rounds=(\d+) ms=([\d.]+) blk=(\d+)")
def arms(p):
    rows = {}
    for l in open(p, errors='replace'):
        m = PAT.search(l)
        if m and m[3] == '1':
            rows.setdefault((int(m[6]), int(m[2])), []).append(float(m[5]))
    a = {}
    for (k, arm), v in rows.items():
        if len(v) == 4:
            a.setdefault(arm, []).append(sum(v) / 4)
    return {arm: st.median(v) for arm, v in sorted(a.items())}, {arm: len(v) for arm, v in sorted(a.items())}
A, nA = arms(sys.argv[1]); B, nB = arms(sys.argv[2])
on = [A[0], A[2], B[1]]; off = [A[1], B[0], B[2]]
print('A medians', {k: round(v, 4) for k, v in A.items()}, nA)
print('B medians', {k: round(v, 4) for k, v in B.items()}, nB)
print('ON level %.4f  OFF level %.4f  (mean of slot medians)' % (st.mean(on), st.mean(off)))
print('per boot: A ON %.4f OFF %.4f | B ON %.4f OFF %.4f' % ((A[0] + A[2]) / 2, A[1], B[1], (B[0] + B[2]) / 2))
print('ON-OFF (slot medians): A %+.4f  B %+.4f  pooled %+.4f' % ((A[0] + A[2]) / 2 - A[1], B[1] - (B[0] + B[2]) / 2,
      ((A[0] + A[2]) / 2 - A[1] + B[1] - (B[0] + B[2]) / 2) / 2))
