#!/usr/bin/env python3
"""把集群 `bash $W/logs/collE.sh` 的输出（端到端回放 wtE 的各点结果）按配置、并发（同时活着的会话树数）求均值和重复差。
  wtE_means.py <collE.txt> [--json]
只统计 POINT_DONE 的点；同一配置在不同 round（wE1、wE2…）里的结果算重复；wEsmoke 和改名挪开的失败目录不算。
输出每档：次数、吞吐均值、吞吐极差占均值的比例、输出 tok/s、1/TPOT p50 / p90、TTFT p50 / p90、命中率 / 理想值、平均在飞请求数、接受长度、请求 e2e p50 / p90。"""
import re, sys, json, collections

KEYS = ("n_req", "fails", "dur", "tput", "out", "i50", "i90", "t50", "t90", "hit", "ideal", "inflight", "al", "rps", "e50", "e90")
PAT = re.compile(r"== (\S+)/(\S+)-c(\d+) POINT_DONE\s+:: e2e c=\d+ n=(\d+) fails=(\d+) dur=([\d.]+)s tput=([\d.]+) out_tok/s=([\d.]+) i50=([\d.]+) i90=([\d.]+) "
                 r"t50=([\d.]+) t90=([\d.]+) hit=([\d.]+)/([\d.]+) inflight=([\d.]+) al=([\d.]+) req/s=([\d.]+) e2e50=([\d.]+) e2e90=([\d.]+)")
rows = collections.defaultdict(lambda: collections.defaultdict(list))  # arm -> lanes -> [dict]
for line in open(sys.argv[1]):
    m = PAT.match(line)
    if not m or m.group(1) == "wEsmoke" or ".failed" in m.group(2):
        continue
    r = dict(zip(KEYS, map(float, m.groups()[3:]))); r["round"] = m.group(1)
    rows[m.group(2)][int(m.group(3))].append(r)

out = {}
for arm in sorted(rows):
    out[arm] = {}
    for c in sorted(rows[arm]):
        rs = rows[arm][c]; n = len(rs)
        mean = {k: sum(r[k] for r in rs) / n for k in KEYS}
        tp = [r["tput"] for r in rs]
        mean["n"] = n; mean["spread"] = (max(tp) - min(tp)) / mean["tput"]; mean["runs"] = [f'{r["round"]}:{r["tput"]:.0f}' for r in rs]
        out[arm][c] = mean

if "--json" in sys.argv:
    json.dump(out, sys.stdout, indent=1)
else:
    for arm, lv in out.items():
        print(arm)
        for c, m in lv.items():
            print(f"  c={c:<2} n={m['n']} tput={m['tput']:7.0f} (±{m['spread'] * 100:4.1f}%) out={m['out']:6.1f} i50={m['i50']:6.1f} i90={m['i90']:6.1f} "
                  f"ttft={m['t50']:.2f}/{m['t90']:.2f} hit={m['hit']:.3f}/{m['ideal']:.3f} infl={m['inflight']:.1f} al={m['al']:.2f} "
                  f"e2e={m['e50']:.2f}/{m['e90']:.2f} req={m['n_req']:.0f} fails={m['fails']:.0f}  [{' '.join(m['runs'])}]")
