"""cmpint.py MODE REF_RESULTS RUN_RESULTS...: CURVE-INT reader (12-18). Compares greedy outputs of each run with REF.
MODE c12: kind c12s keyed (t, s): ids + logprobs bitwise (gate), cached tokens equal (gate), lat_s mean for t=0 (cold
          prefill) and t>=1 (extend onto a cached prefix); kind c12q: ok / total and mean lat_s (smoke).
MODE t:   kind g1c keyed (b, i): b=1 ids + logprobs bitwise (gate); b=16 and kind g1d (i) equality reported (info, batch
          timing can differ); g1srv g1d wall s (prefill-dominated timing proxy) and step medians if present.
Prints one line per run plus a VERDICT line for the gate."""
import json
import statistics
import sys


def load(p):
    out = []
    for l in open(p):
        if l.startswith('{'):
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    return out


def cmp(ref, run):
    n = eq_ids = eq_lps = 0
    first = None
    dlp = 0.0
    for k, r in ref.items():
        x = run.get(k)
        if x is None:
            continue
        n += 1
        if x['ids'] == r['ids']:
            eq_ids += 1
            if x['lps'] == r['lps']:
                eq_lps += 1
            else:
                dlp = max(dlp, max(abs(a - b) for a, b in zip(x['lps'], r['lps'])))
        elif first is None:
            first = (k, next(i for i, (a, b) in enumerate(zip(x['ids'], r['ids'])) if a != b) if any(
                a != b for a, b in zip(x['ids'], r['ids'])) else 'len')
    return n, eq_ids, eq_lps, dlp, first


mode, refp, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
R = load(refp)
ok_all = True
if mode == 'c12':
    key = lambda d: (d['t'], d['s'])
    ref = {key(d): d for d in R if d.get('kind') == 'c12s'}
    print(f'REF {refp} c12s n {len(ref)}')
    for p in [refp] + runs:
        D = load(p)
        run = {key(d): d for d in D if d.get('kind') == 'c12s'}
        n, ei, el, dlp, first = cmp(ref, run)
        cach = sum(1 for k, r in ref.items() if k in run and run[k].get('cached') == r.get('cached'))
        hit = [d['cached'] / max(1, d['prompt']) for d in run.values() if d['t'] >= 1 and d.get('cached') is not None]
        l0 = [d['lat_s'] for d in run.values() if d['t'] == 0]
        l1 = [d['lat_s'] for d in run.values() if d['t'] >= 1]
        q = [d for d in D if d.get('kind') == 'c12q']
        qok = sum(1 for d in q if d.get('ok'))
        ql = [d['lat_s'] for d in q if d.get('ok')]
        good = n == len(ref) and ei == el == n and cach == n and len(ref) > 0 and qok == len(q) and len(q) > 0
        ok_all &= good
        print(f'{p}: c12s {n}/{len(ref)} ids {ei} lps {el} max|dlp| {dlp:.3g} first-div {first} cached-equal {cach} '
              f'hit(t>=1) {statistics.mean(hit) if hit else 0:.4f} lat t0 {statistics.mean(l0) if l0 else 0:.4f} '
              f't>=1 {statistics.mean(l1) if l1 else 0:.4f} | c12q ok {qok}/{len(q)} lat {statistics.mean(ql) if ql else 0:.3f}'
              f' {"OK" if good else "FAIL"}')
else:
    ref1 = {(d['b'], d['i']): d for d in R if d.get('kind') == 'g1c'}
    refd = {d['i']: d for d in R if d.get('kind') == 'g1d'}
    print(f'REF {refp} g1c n {len(ref1)} g1d n {len(refd)}')
    for p in [refp] + runs:
        D = load(p)
        run1 = {(d['b'], d['i']): d for d in D if d.get('kind') == 'g1c'}
        b1r = {k: v for k, v in ref1.items() if k[0] == 1}
        n, ei, el, dlp, first = cmp(b1r, run1)
        n16, e16, l16, d16, _ = cmp({k: v for k, v in ref1.items() if k[0] != 1}, run1)
        nd, ed, ld, dd, _ = cmp(refd, {d['i']: d for d in D if d.get('kind') == 'g1d'})
        srv = [d for d in D if d.get('kind') == 'g1srv']
        g1d_s = [d.get('s') for d in srv if d.get('part') == 'g1d']
        good = n == len(b1r) and n > 0 and ei == el == n
        ok_all &= good
        print(f'{p}: g1c b1 {n}/{len(b1r)} ids {ei} lps {el} max|dlp| {dlp:.3g} first-div {first} | b16 {n16} ids {e16} '
              f'lps {l16} max|dlp| {d16:.3g} | g1d {nd} ids {ed} lps {ld} max|dlp| {dd:.3g} wall_s {g1d_s} '
              f'{"OK" if good else "FAIL"}')
print('VERDICT', 'PASS' if ok_all else 'FAIL', mode)
