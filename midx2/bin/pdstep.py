#!/usr/bin/env python3
"""pdstep.py LOGS_DIR (MIDX2; cluster, stdlib, streamed, text only): server-side decode step of each TP1 decode worker of a
PD run, from its 'Decode batch' lines: step_ms = 1000 * B * accept_len / gen_throughput (decode-log-interval 10).
Lines whose wall time falls in the first third of each log are dropped (boot, warmup primers). One line per worker and B:
  PDSTEP <log> B=<b> median [p25, p75] n=<lines> AL=<median>   plus the share of logged lines at each B,
and the engaged TP1 key lines (count per worker), so a PD screen's D step can be put next to tp1-m16b's isolated B1."""
import glob
import os
import re
import statistics
import sys

PAT = re.compile(r"Decode batch[^\n]*?#running-req: (\d+)[^\n]*?accept len: ([\d.]+)[^\n]*?"
                 r"gen throughput \(token/s\): ([\d.]+)")
KEYS = ['Q38_TP1_LOWM_ROUTES on', 'Q38_QKV_T32 compiled', 'Q38_KV_PRESTORE_ACTIVE', 'GDN verify path engaged',
        'Spec scalar cache', 'L67_DRAFT_LAST', 'MTP draft MoE FlashInfer module', 'one-warp-a-row',
        "'disaggregation_decode_extra_slots': 16", 'raising effective_mamba_size', 'die-local', 'DIE_LOCAL']


def q(v, f):
    s = sorted(v)
    return s[min(len(s) - 1, int(f * len(s)))]


for f in sorted(glob.glob(os.path.join(sys.argv[1], '*decode*.out'))):
    rows, keys = [], dict.fromkeys(KEYS, 0)
    with open(f, errors='replace') as fh:
        for ln in fh:
            for k in KEYS:
                if k in ln:
                    keys[k] += 1
            m = PAT.search(ln)
            if m and float(m[3]) > 0:
                b, al, g = int(m[1]), float(m[2]), float(m[3])
                rows.append((b, al, 1000.0 * b * al / g))
    rows = rows[len(rows) // 3:]
    name = os.path.basename(f)
    if not rows:
        print(f'PDSTEP {name} no decode lines')
        continue
    n = len(rows)
    for b in sorted({r[0] for r in rows}):
        st = [r[2] for r in rows if r[0] == b]
        al = [r[1] for r in rows if r[0] == b]
        print(f'PDSTEP {name} B={b} {statistics.median(st):.4f} [{q(st, .25):.4f}, {q(st, .75):.4f}] n={len(st)} '
              f'share={len(st) / n:.3f} AL={statistics.median(al):.3f}')
    print(f'PDKEYS {name} ' + ' '.join(f'{k.replace(" ", "_")}={v}' for k, v in keys.items()))
