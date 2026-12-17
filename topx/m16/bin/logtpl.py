#!/usr/bin/env python3
"""logtpl.py SERVER_LOG [REF_LOG] (TOPX14; cluster, one shot, text only): per-rank templates of a C1 server log's
served-path lines (engaged / in use / active / fused / module / fallback / refused / miss / skipped). Numbers become '#'.
With REF_LOG: prints the templates present on all 4 ranks in REF but not in LOG (MISSING) and the reverse (EXTRA)."""
import re
import sys

KW = re.compile(r'ENGAGED|engaged|in use|[Aa]ctive|fused|[Mm]odule|FALLBACK|[Ff]allback|REFUSED|[Rr]efused|'
                r'capture miss|CAPTURE_MISS|skipped|Traceback|CUDA error|NaN', re.I)
TP = re.compile(r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)? TP(\d+)\b")
RK = re.compile(r"\brank[= ](\d+)")
NUM = re.compile(r'0x[0-9a-f]+|\d+(?:\.\d+)?')


def tpl(path):
    out = {}
    for ln in open(path, errors='replace'):
        if not KW.search(ln):
            continue
        m = TP.search(ln)
        r = m.group(1) if m else (RK.search(ln).group(1) if RK.search(ln) else 'u')
        msg = ln.rstrip('\n')
        i = msg.find('] ')
        msg = msg[i + 2:] if m and i >= 0 else msg
        msg = re.sub(r'\s+', ' ', NUM.sub('#', msg))[:150]
        out.setdefault(msg, set()).add(r)
    return out


if __name__ != '__main__':
    pass
elif len(sys.argv) == 2:
    A = tpl(sys.argv[1])
    for t in sorted(A):
        print(f"{''.join(sorted(A[t])):>5} | {t}")
else:
    A, B, R4 = tpl(sys.argv[1]), tpl(sys.argv[2]), {'0', '1', '2', '3'}
    full = lambda d: {t for t, r in d.items() if R4 <= r}
    print('MISSING (all 4 ranks in REF, not in LOG on all 4):')
    for t in sorted(full(B) - full(A)):
        print(f"  {''.join(sorted(A.get(t, set()))) or '-':>5} | {t}")
    print('EXTRA (all 4 ranks in LOG, not in REF on all 4):')
    for t in sorted(full(A) - full(B)):
        print(f"  {''.join(sorted(B.get(t, set()))) or '-':>5} | {t}")
