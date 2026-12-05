#!/usr/bin/env python3
"""把模拟结果（results/q38sim.json）和实测点（plots/pareto_points_wtE.json）拼成 pareto_chart.py 的输入。
用法：q38sim_points.py <q38sim.json> <pareto_points_wtE.json> <out.json>"""
import json, sys

sim = json.load(open(sys.argv[1]))
meas = {se["key"]: se for se in json.load(open(sys.argv[2]))["series"]}


def pts(key, levels):
    return [{"c": c, "p50": round(sim[key][str(c)]["i50"], 1), "p90": round(sim[key][str(c)]["i90"], 1),
             "t50": round(sim[key][str(c)]["t50"], 2), "t90": round(sim[key][str(c)]["t90"], 2),
             "tput": round(sim[key][str(c)]["tput"]), "label": f"{c} 棵"} for c in levels if str(c) in sim[key]]


L9 = [1, 8, 16, 32, 48, 64, 80, 96, 128]
LX = L9 + [160, 192, 256]
series = [
    {"key": "meas", "name": "实测 x6", "color": "#00b894", "points": meas["ours"]["points"]},
    {"key": "sim", "name": "模拟 x6（检验）", "color": "#00b894", "dash": "5 4", "hollow": True,
     "label_default": None, "points": pts("meas/x6", L9)},
    {"key": "best", "name": "换成现有最快 kernel", "color": "#257de0", "label_default": None, "points": pts("best_e2e/x6", LX)},
    {"key": "roofc", "name": "Roofline（持续频率）", "color": "#f47230", "label_default": None, "points": pts("roof_clk/x6", LX)},
    {"key": "roof", "name": "Roofline（数据手册）", "color": "#f47230", "dash": "2 5", "hollow": True,
     "label_default": None, "points": pts("roof/x6", LX)},
    {"key": "x7m", "name": "实测 x7", "color": "#8e5bd9", "label_default": None, "points": meas["x7"]["points"]},
    {"key": "x7r", "name": "Roofline + x7 调度", "color": "#8e5bd9", "dash": "5 4", "hollow": True,
     "label_default": None, "points": pts("roof_clk/x7", LX)},
]
cfg = {
    "title": "Qwen3.8-27B · 1×H100 · 实测、模拟和 Roofline 的 Pareto 线（同一份端到端回放负载）",
    "subtitle": "每个点是「同时活着的会话树数」，越靠右上越好。模拟 = 算子层的时间放进调度模拟器回放同一批会话树；Roofline 两条用理想命中、没有系统开销。",
    "footnote": [
        "实测：每点新起服务，预热 5 分钟 + 计分 15 分钟。模拟：同一个 harness 的调度器 + 单 GPU 调度模型（短 prefill 优先，x6 = 有 prefill 就先 prefill），不跑预热。",
        "绿虚线是对模拟器的检验：用现在 kernel 的实测时间 + 8.5% 端到端开销 + 3% 选批开销 + 每档实测的命中缺口，吞吐各档和实测差 5% 以内；Interactivity p50 在 80 棵以下差 20% 以内，96 / 128 棵低 30%。",
        "Roofline（持续频率）：连续跑 FP8 GEMM 时卡顶在 680–700 W 的功耗墙，频率降到约 1.4 GHz，算力按 78 折算（1,544 TFLOPS）；带宽 3.35 TB/s，算子之间零开销，命中取理想值。数据手册 = 1,979 TFLOPS。",
        "紫色：x7 的调度（prefill 每 1024 个 token 让 decode 一轮）。Roofline 的 kernel 配 x6 的调度，64 棵以上 p90 仍然塌到 20 左右：p90 这一段的差距在调度，不在 kernel。128 棵以上没有实测点。",
    ],
    "ymax": 120000, "yticks": [0, 20000, 40000, 60000, 80000, 100000, 120000],
    "x": {"p50": {"max": 560, "ticks": [0, 80, 160, 240, 320, 400, 480, 560],
                  "label": "Interactivity p50 = 1 / (TPOT 的 p50)，每个用户的输出 token/s，中位数"},
          "p90": {"max": 480, "ticks": [0, 80, 160, 240, 320, 400, 480],
                  "label": "Interactivity p90 = 1 / (TPOT 的 p90)，最慢 10% 请求的水平"}},
    "arrows": ["meas", "roofc"],
    "series": series,
    "labels": {
        "p50": {"meas/8": None, "meas/16": None, "meas/80": None, "meas/96": None, "meas/48": [-12, 14], "meas/32": [-12, 14],
                "meas/64": [-12, 14], "meas/1": [0, 16], "meas/128": [10, 4],
                "roofc/1": [0, -10], "roofc/32": [10, -8], "roofc/64": [10, -6], "roofc/96": [10, -6], "roofc/128": [-9, 4], "roofc/256": [-9, 4],
                "roof/256": [10, 4]},
        "p90": {"meas/8": None, "meas/16": None, "meas/48": None, "meas/80": None, "meas/96": None,
                "meas/64": None, "meas/32": None, "meas/1": [0, 16], "meas/128": None,
                "roofc/1": [0, -10], "roofc/32": [10, -8], "roofc/256": [10, 4], "roof/256": [10, 4],
                "x7r/64": [10, -6], "x7r/128": [10, -6], "x7r/256": [10, -4]},
    },
    "levels": LX, "label_text": {}, "no_arrows": ["p50", "p90"],
}
json.dump(cfg, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
for se in series:
    print(se["key"], [(p["c"], p["tput"], p["p50"], p["p90"]) for p in se["points"]])
