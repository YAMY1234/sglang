#!/usr/bin/env python3
"""从 wtE_means.py --json 的结果生成端到端回放的 Pareto 图输入（pareto_chart.py 的 points.json）。
  wtE_points.py <means.json> <layout.json> <out.json>
layout.json 放标题、脚注、坐标范围、标签偏移，以及每条线对应哪个 arm（series[i].arm，可以是列表）；数据点由这里填，缺的档跳过。"""
import json, sys

m = json.load(open(sys.argv[1])); cfg = json.load(open(sys.argv[2]))
if "base" in cfg:   # 可选 "base": "<另一个 layout 文件名>"：先读它，再用本文件的顶层键覆盖（TTFT 图复用主图的 series 定义）
    import os
    base = json.load(open(os.path.join(os.path.dirname(sys.argv[2]), cfg.pop("base")))); base.update(cfg); cfg = base
for se in cfg["series"]:
    arms = se["arm"] if isinstance(se["arm"], list) else [se["arm"]]   # 多个 arm 合成一条线：同一档取列表里先出现的
    lv = {}
    for a in reversed(arms):
        lv.update(m.get(a, {}))
    # 可选 "pool_from": N —— N 棵及以上的档，把列表里各 arm 的各次跑合在一起求均值（按次数加权）；以下的档仍取先出现的 arm
    if "pool_from" in se:
        for c in {c for a in arms for c in m.get(a, {}) if int(c) >= se["pool_from"]}:
            rs = [m[a][c] for a in arms if c in m.get(a, {})]
            n = sum(r["n"] for r in rs)
            lv[c] = {k: sum(r[k] * r["n"] for r in rs) / n for k in ("i50", "i90", "t50", "t90", "tput")}
    # 可选：只画这些档（layout 顶层的 "series_levels": {"<series>": [...]} 优先，其次是某条线的 "levels"，再次是顶层 "levels"）
    keep = cfg.get("series_levels", {}).get(se["key"], se.get("levels", cfg.get("levels")))
    se["points"] = [{"c": int(c), "p50": round(r["i50"], 1), "p90": round(r["i90"], 1), "t50": round(r["t50"], 2), "t90": round(r["t90"], 2), "tput": round(r["tput"]), "label": f"{int(c)} 棵"} for c, r in sorted(lv.items(), key=lambda kv: int(kv[0])) if keep is None or int(c) in keep]
    for pt in se["points"]:   # 可选 layout["label_text"]：{"<series>/<c>": "80 / 96 棵"}，两个点挨着时合成一个标签
        pt["label"] = cfg.get("label_text", {}).get(f'{se["key"]}/{pt["c"]}', pt["label"])
    print(se["key"], se["arm"], se["points"])
json.dump(cfg, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
