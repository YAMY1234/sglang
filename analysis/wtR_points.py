#!/usr/bin/env python3
"""从 wtR_means.py --json 的结果生成变体 R 的 Pareto 图输入（pareto_chart.py 的 points.json）。
  wtR_points.py <means.json> <layout.json> <out.json>
layout.json 放标题、脚注、坐标范围、标签偏移；三条线的数据点由这里填：
  基线 = b0-main-fp8-mtp；他的配置 = 每档用 wta-s4，他的分档预设 wt-c<N> 比 S4 高 2% 以上（超过重复差）才换成预设；我们的 = x2-s7-bf16-ckpt3。"""
import json, sys

m = json.load(open(sys.argv[1])); cfg = json.load(open(sys.argv[2]))
LV = ["1", "4", "8", "16"]
pt = lambda c, r: {"c": int(c), "p50": round(r["i50"], 1), "p90": round(r["i90"], 1), "tput": round(r["tput"])}
his, pick = [], {}
for c in LV:
    cand = {"S4": m["wta-s4"][c]}
    if c in m.get(f"wt-c{c}", {}): cand[f"预设 c{c}"] = m[f"wt-c{c}"][c]
    k = max(cand, key=lambda k: cand[k]["tput"] * (1.02 if k == "S4" else 1)); pick[c] = k; his.append(pt(c, cand[k]))
data = {"base": [pt(c, m["b0-main-fp8-mtp"][c]) for c in LV], "his": his, "x2": [pt(c, m["x2-s7-bf16-ckpt3"][c]) for c in LV]}
for se in cfg["series"]: se["points"] = data[se["key"]]
json.dump(cfg, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
print("his pick:", pick)
for k, v in data.items(): print(k, v)
