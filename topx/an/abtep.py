"""abtep.py SERVER_LOG [--ref K] [--ranks]: q38_ab one-boot A/B at TEP4 (4 TP ranks in one log).

Checks lockstep (every rank logs the same (blk, arm, bs) sequence), then reads the rank-mean block ms per batch size.
TOOLS16 (12-16): slot effects, not palindrome position. A/A runs with identical arms (tools16 posaa1) show that each
captured arm (graph instance) has its own offset (-7..+3 us/step for 5 arms), and that the doubled end-of-palindrome
block adds nothing (+0.2 +- 1.2 us). So the reader:
- fits every arm's offset at once: rank-mean block ms = per-run line (a run = full blocks between request boundaries;
  its first block dropped) + arm offset, outlier blocks (|resid| > 4 MAD) trimmed, offsets relative to the reference
  config (arm K's overlay, default arm 0's), averaged over all its slots;
- groups arms by identical overlay, so a config held in several slots is read as one config;
- prints A-B per config over all its slots, and position-matched (mid - mid, end - end; end = an arm whose blocks are
  all doubled in the sequence, i.e. arm 0 and n-1 of the default palindrome);
- prints the bias line: the reference config's end slots - its mid slots (needs both, e.g. arms [R, C, R, C, R]);
- prints the slot sd: spread of same-config arms around their config mean (pooled); the A-B se adds it per slot.
SGLANG_Q38_AB_SEQ (custom sequence) is read from the 'Q38_AB on' line; without it the default palindrome is assumed."""
import ast
import json
import re
import statistics as st
import sys

PAT = re.compile(r"TP(\d+)[^\]]*\].*Q38_AB_BLOCK arm=(\d+) bs=(\d+) rounds=(\d+) ms=([\d.]+) blk=(\d+)")
ON = re.compile(r"Q38_AB on: (\d+) arms (\[.*\]), block (\d+) rounds, skip (\d+)")
args = [a for a in sys.argv[1:] if not a.startswith('--')]
REF = int(sys.argv[sys.argv.index('--ref') + 1]) if '--ref' in sys.argv else 0
if '--ref' in sys.argv:
    args.remove(str(REF))
rows, on = {}, None
for line in open(args[0], errors='replace'):
    m = PAT.search(line)
    if m:
        tp, a, bs, r, ms, k = int(m[1]), int(m[2]), int(m[3]), int(m[4]), float(m[5]), int(m[6])
        rows.setdefault(tp, []).append((k, a, bs, r, ms))
    elif on is None and 'Q38_AB on:' in line:
        on = line
seqs = {tp: [(k, a, bs) for k, a, bs, r, ms in v] for tp, v in rows.items()}
ref = seqs.get(0, [])
lock = all(s == ref for s in seqs.values())
print('ranks', sorted(rows), 'blocks', {tp: len(v) for tp, v in rows.items()}, 'lockstep', lock)
if not rows:  # TOOLS17: rc 0 like abtep.py (no q38_ab blocks is not an error for a drop-in reader)
    sys.exit(0)
n = max(a for v in rows.values() for _, a, *_ in v) + 1
cfgs, block, skip = [{}] * n, 40, 4
if on:
    m = ON.search(on)
    if m:
        n = int(m[1])
        cfgs = ast.literal_eval(m[2])
        block, skip = int(m[3]), int(m[4])
    ms_ = re.search(r'seq \[([0-9, ]+)\]', on)
seq = [int(x) for x in ms_[1].split(',')] if on and ms_ else list(range(n)) + list(reversed(range(n)))
P = len(seq)
key = [json.dumps(c, sort_keys=True) for c in cfgs]
cname = {}
for k in key:
    cname.setdefault(k, 'R' if k == key[REF] else f'C{len([v for v in cname.values() if v != "R"]) + 1}')
dbl = [seq[(p + 1) % P] == seq[p] or seq[p - 1] == seq[p] for p in range(P)]
pos = {}
for a in range(n):
    d = [dbl[p] for p in range(P) if seq[p] == a]
    pos[a] = 'end' if d and all(d) else 'mid' if not any(d) else 'mixed'
print('seq', seq, 'period', P, '| arms', ' '.join(f'a{a}:{cname[key[a]]}/{pos[a]}' for a in range(n)),
      '|', {v: json.loads(k) for k, v in cname.items()})


def fit(blks):
    """blks: (blk, arm, rounds, ms) in time order -> {arm: (offset_us, se_us, n)}, resid sd, trimmed count."""
    full = 0.8 * (block - skip)
    runs, cur = [], []
    for k, a, r, ms in blks:
        if r < full:
            runs.append(cur)
            cur = []
        else:
            cur.append((k, a, ms * 1000))
    runs.append(cur)
    runs = [x[1:] for x in runs if len(x) > 3]
    pts = [(i, k - x[0][0], a, y) for i, x in enumerate(runs) for k, a, y in x]
    if not pts:
        return {}, 0, 0
    keep = [True] * len(pts)
    eff = {a: 0.0 for a in range(n)}
    refs = [a for a in range(n) if key[a] == key[REF]]
    for _ in range(3):
        for _ in range(40):  # backfit: per-run line on y - offset, then offsets on y - line
            line = {}
            for i in range(len(runs)):
                q = [(t, y - eff[a]) for (j, t, a, y), kp in zip(pts, keep) if j == i and kp]
                if len(q) < 3:
                    line[i] = (st.fmean(y for _, y in q) if q else 0.0, 0.0)
                    continue
                mt, my = st.fmean(t for t, _ in q), st.fmean(y for _, y in q)
                sxx = sum((t - mt) ** 2 for t, _ in q)
                b1 = sum((t - mt) * (y - my) for t, y in q) / sxx if sxx else 0.0
                line[i] = (my - b1 * mt, b1)
            res = {}
            for (j, t, a, y), kp in zip(pts, keep):
                if kp:
                    res.setdefault(a, []).append(y - line[j][0] - line[j][1] * t)
            new = {a: st.fmean(v) for a, v in res.items()}
            if not any(a in new for a in refs):  # TOOLS17: no reference-config block at this bs: no offsets vs R
                return {}, 0, 0
            c = st.fmean(new[a] for a in refs if a in new)
            eff = {a: new.get(a, 0.0) - c for a in range(n)}
        rr = [y - line[j][0] - line[j][1] * t - eff[a] for j, t, a, y in pts]
        mad = 1.4826 * st.median(abs(x) for x, kp in zip(rr, keep) if kp)
        keep = [abs(x) < 4 * mad for x in rr]
    sd = st.pstdev([x for x, kp in zip(rr, keep) if kp])
    cnt = {}
    for (j, t, a, y), kp in zip(pts, keep):
        cnt[a] = cnt.get(a, 0) + kp
    return {a: (eff[a], sd / cnt[a] ** .5, cnt[a]) for a in cnt}, sd, keep.count(False)


def mean_of(eff, arms):
    arms = [a for a in arms if a in eff]
    if not arms:
        return None
    return st.fmean(eff[a][0] for a in arms), (sum(eff[a][1] ** 2 for a in arms) ** .5) / len(arms), len(arms)


def summarize(blks, tag):
    for bs in sorted({b[2] for b in blks}):
        sel = [(k, a, r, ms) for k, a, b, r, ms in blks if b == bs]
        if len(sel) < 4 * n:
            continue
        med = {a: (len([1 for x in sel if x[1] == a]), round(st.median(x[3] for x in sel if x[1] == a), 4))
               for a in sorted({x[1] for x in sel})}
        eff, sd, trim = fit(sel)
        print(tag, 'bs', bs, 'arms (blocks, median ms)', med)
        if not eff:
            continue
        print(tag, 'bs', bs, f'slot offsets vs R (us, resid sd {sd:.1f}, {trim} trimmed):',
              ' '.join(f'a{a}{e:+.2f}±{s:.2f}' for a, (e, s, _) in sorted(eff.items())))
        groups = {}
        for a in range(n):
            groups.setdefault(cname[key[a]], []).append(a)
        dev = [eff[a][0] - st.fmean(eff[b][0] for b in g if b in eff) for g in groups.values() if len(g) > 1
               for a in g if a in eff]
        dof = sum(len([a for a in g if a in eff]) - 1 for g in groups.values() if len(g) > 1)
        slot = (sum(x * x for x in dev) / dof) ** .5 if dof > 0 else None
        print(tag, 'bs', bs, 'slot sd (same-config arms around their config mean):',
              f'{slot:.2f} us ({dof} dof)' if slot is not None else 'n/a (no config holds 2+ slots)')
        for c, g in groups.items():
            if c == 'R':
                continue
            out = []
            for lab, ca, ra in (('all', g, groups['R']),
                                ('mid-mid', [a for a in g if pos[a] == 'mid'], [a for a in groups['R'] if pos[a] == 'mid']),
                                ('end-end', [a for a in g if pos[a] == 'end'], [a for a in groups['R'] if pos[a] == 'end'])):
                x, y = mean_of(eff, ca), mean_of(eff, ra)
                if x and y:
                    se = (x[1] ** 2 + y[1] ** 2) ** .5
                    tot = (se ** 2 + (slot or 0) ** 2 * (1 / x[2] + 1 / y[2])) ** .5
                    out.append(f'{lab} {(x[0] - y[0]) / 1000:+.4f} ms (se fit {se / 1000:.4f}, with slot sd '
                               f'{tot / 1000:.4f}; slots {x[2]} vs {y[2]})')
            print(tag, 'bs', bs, f'A-B {c} - R:', ' | '.join(out) or 'n/a')
        e, m = (mean_of(eff, [a for a in groups['R'] if pos[a] == p]) for p in ('end', 'mid'))
        print(tag, 'bs', bs, 'bias R end - R mid:', f'{(e[0] - m[0]):+.2f} us (se {(e[1] ** 2 + m[1] ** 2) ** .5:.2f}; '
              f'slots {e[2]} vs {m[2]})' if e and m else 'n/a (R needs end and mid slots, e.g. arms [R, C, R, C, R])',
              )


if '--ranks' in sys.argv:
    for tp in sorted(rows):
        summarize(rows[tp], f'TP{tp}')
if lock:
    summarize([(k, a, bs, r, st.fmean(rows[tp][i][4] for tp in rows)) for i, (k, a, bs, r, _) in enumerate(rows[0])],
              'MEAN')
else:
    print('not in lockstep: per-rank readout only')
    for tp in sorted(rows):
        summarize(rows[tp], f'TP{tp}')
