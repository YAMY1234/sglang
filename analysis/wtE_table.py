#!/usr/bin/env python3
"""把 wtE_means.py --json 的结果打成 README 用的 markdown 表（行 = 配置，列 = 同时活着的会话树数）。
  wtE_table.py <means.json> [arm=显示名 ...]     不给 arm 就按 JSON 里的顺序全打
每格：吞吐 tok/s · 1/TPOT p50 / p90 · TTFT p50 / p90 s · 请求耗时 p50 / p90 s · 命中 / 理想 · 平均在跑请求数（次数，多次时是均值）。"""
import json, sys

m = json.load(open(sys.argv[1]))
rows = [a.split("=", 1) if "=" in a else [a, a] for a in sys.argv[2:]] or [[a, a] for a in m]
lanes = sorted({int(c) for a, _ in rows for c in m.get(a, {})})
print("| 配置 | " + " | ".join(f"N={c}" for c in lanes) + " |")
print("|---|" + "---|" * len(lanes))
for arm, name in rows:
    cells = []
    for c in lanes:
        r = m.get(arm, {}).get(str(c))
        cells.append("—" if r is None else
                     f"{r['tput']:,.0f} · {r['i50']:.1f} / {r['i90']:.1f} · {r['t50']:.2f} / {r['t90']:.2f} · {r['e50']:.2f} / {r['e90']:.2f} · "
                     f"{r['hit']:.3f} / {r['ideal']:.3f} · {r['inflight']:.1f}（{r['n']}）")
    print(f"| {name} | " + " | ".join(cells) + " |")
