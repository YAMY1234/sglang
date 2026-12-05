#!/usr/bin/env python3
"""饱和吞吐的阶梯：从现状一步步去掉缓存缺口、系统开销，换 kernel，到 Roofline，每一步各跑一次系统模拟（x6 调度）。
用法：q38sim_ladder.py <trees.json.gz> <out.json>   # 约 5 分钟；192 棵和 256 棵都跑，每级取两档里吞吐高的那个"""
import gzip, json, os, sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, "..", "scripts", "wtR"))
import q38sim as q, replay

tf = json.load(gzip.open(sys.argv[1], "rt"))
cal = json.load(open(os.path.join(here, "..", "results", "q38sim-cal.json")))["128"]   # 128 棵以上沿用 128 棵的接受长度和命中缺口
STEPS = [("meas", "现状", "meas", cal["miss"]),
         ("hit", "缓存命中补到理想值", "meas", 0.0),
         ("ovh", "去掉系统开销", "cur", 0.0),
         ("best", "GEMM 换成现有最快的 kernel", "best", 0.0),
         ("roof_clk", "所有 kernel 到功耗墙下的 Roofline", "roof_clk", 0.0),
         ("roof", "去掉功耗墙（数据手册算力）", "roof", 0.0)]
out = {"steps": []}
for key, name, prof, miss in STEPS:
    best = None
    for c in (192, 256):
        r = q.simulate(tf["trees"], tf["measure"], c, f"c{c}-w300-d900", 900.0, q.Server(prof, "x6", cal["al"], miss), replay)
        r.pop("rows")
        print(key, c, round(r["tput"]), r["busy"], flush=True)
        if best is None or r["tput"] > best["tput"]:
            best = dict(r, level=c)
    out["steps"].append(dict(key=key, name=name, **best))
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
