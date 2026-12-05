#!/usr/bin/env python3
"""把集群 `bash $W/logs/collR.sh` 的输出（变体 R 多轮回放的各次结果）按配置、并发求均值和重复差。
  wtR_means.py <collR.txt> [--json]
只统计跑完整档的行；同一配置在不同 round（wR1、wR2…）里的结果算重复。
输出每档：次数、吞吐均值、吞吐极差占均值的比例、1/TPOT p50 / p90 均值、TTFT p50 / p90 均值、命中率均值 / 理想值。"""
import re, sys, json, collections

rows = collections.defaultdict(lambda: collections.defaultdict(list))  # arm -> c -> [dict]
arm = None
for line in open(sys.argv[1]):
    m = re.match(r"== (\S+)/(\S+) ", line)
    if m:
        arm = m.group(2); continue
    m = re.match(r"c=(\d+) n=\d+ tput=(\d+) i50=([\d.]+) i90=([\d.]+) t50=([\d.]+) t90=([\d.]+) hit=([\d.]+)/([\d.]+) al=([\d.]+)", line)
    if m and arm:
        c = int(m.group(1))
        rows[arm][c].append(dict(zip(("tput", "i50", "i90", "t50", "t90", "hit", "ideal", "al"), map(float, m.groups()[1:]))))

out = {}
for arm in sorted(rows):
    out[arm] = {}
    for c in sorted(rows[arm]):
        rs = rows[arm][c]; n = len(rs)
        mean = {k: sum(r[k] for r in rs) / n for k in rs[0]}
        tp = [r["tput"] for r in rs]
        mean["n"] = n; mean["spread"] = (max(tp) - min(tp)) / mean["tput"]
        out[arm][c] = mean

if "--json" in sys.argv:
    json.dump(out, sys.stdout, indent=1)
else:
    for arm, lv in out.items():
        print(arm)
        for c, m in lv.items():
            print(f"  c={c:<2} n={m['n']} tput={m['tput']:7.0f} (±{m['spread'] * 100:4.1f}%) i50={m['i50']:6.1f} i90={m['i90']:6.1f} "
                  f"ttft={m['t50']:.2f}/{m['t90']:.2f} hit={m['hit']:.3f}/{m['ideal']:.3f} al={m['al']:.2f}")
