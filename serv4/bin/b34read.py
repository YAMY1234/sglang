"""b34read.py RUN_DIR (SERV4, Hecate one shot, stdlib): decode step per batch k from a tp4mb run with MB_BN '2 3 4'.
Server basis (clean): TP0 'Decode batch' lines of g_A/server.log, step = 1000 * k * accept_len / gen_throughput, kept only
when the previous Decode line had the same k with no Prefill line between (no admission inside the 10/40-round interval).
Client basis (mixed, for reference): per-stream step_ms of kinds pass / pass_b2..4 in results.jsonl."""
import collections
import json
import re
import statistics as st
import sys

run = sys.argv[1]
DEC = re.compile(r'TP0[^\]]*\] Decode batch, #running-req: (\d+),.*accept len: ([\d.]+).*cuda graph: (\w+), gen throughput \(token/s\): ([\d.]+)')
PRE = re.compile(r'TP0[^\]]*\] Prefill batch')
by, cg, prev = collections.defaultdict(list), collections.Counter(), None
for l in open(run + '/g_A/server.log', errors='replace'):
    if PRE.search(l):
        prev = None
        continue
    m = DEC.search(l)
    if not m:
        continue
    k, al, g, gt = int(m[1]), float(m[2]), m[3], float(m[4])
    if prev == k and gt > 0:
        by[k].append(1000 * k * al / gt)
        cg[(k, g)] += 1
    prev = k
print('SERVER step by k (clean intervals): k n median p10 p90 ms | cuda-graph True/False')
for k in sorted(by):
    v = sorted(by[k])
    print(f'  k={k} n={len(v)} median {st.median(v):.4f} p10 {v[len(v) // 10]:.4f} p90 {v[(9 * len(v)) // 10]:.4f}'
          f' | graph {cg[(k, "True")]}/{cg[(k, "False")]}')
if 1 in by:
    b1 = st.median(by[1])
    print('  ratios to k=1:', ' '.join(f'k{k} {st.median(by[k]) / b1:.3f} ({st.median(by[k]) - b1:+.3f})' for k in sorted(by) if k > 1))
cl = collections.defaultdict(list)
for l in open(run + '/results.jsonl'):
    try:
        d = json.loads(l)
    except ValueError:
        continue
    if str(d.get('kind', '')).startswith('pass') and d.get('step_ms'):
        cl[d['kind']].append(d['step_ms'])
print('CLIENT per-stream step (prefill-contaminated for bN):')
for k in sorted(cl):
    v = sorted(cl[k])
    print(f'  {k}: n {len(v)} median {st.median(v):.4f} min {v[0]:.4f} max {v[-1]:.4f}')
eng = collections.defaultdict(set)
for l in open(run + '/g_A/server.log', errors='replace'):
    if 'ENGAGED' in l or 'FALLBACK' in l or 'CAPTURE_MISS' in l:
        key = re.sub(r'rank=\d', 'rank=*', re.sub(r'^\[[^\]]*\] ', '', l.strip())).split(' rows=')[0][:60]
        eng[key].update(re.findall(r'rows=(\d+)', l))
print('ENGAGEMENT rows seen:')
for k in sorted(eng):
    print(f'  {k} rows={sorted(eng[k], key=int)}')
