#!/usr/bin/env python3
"""同时在跑的请求数上限扫描（模拟）：q38sim_capsweep.py <项目根目录> <棵数,…> <上限,…> <x6,x7> <out.json>
每个组合输出吞吐、Interactivity、TTFT 和 decode 前向的平均 / 最大 batch。"""
import gzip, json, os, sys
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "analysis")); sys.path.insert(0, os.path.join(root, "scripts", "wtR"))
import q38sim, replay
tf = json.load(gzip.open(os.path.join(root, "results/wtR-workload/wR_cc256k_s0.trees.json.gz"), "rt"))
cal = json.load(open(os.path.join(root, "results/q38sim-cal.json")))
levels = [int(x) for x in sys.argv[2].split(",")]
caps = [int(x) for x in sys.argv[3].split(",")]
out = {}
for pol in sys.argv[4].split(","):
    for c in levels:
        k = cal.get(str(c), cal["128"])
        for cap in caps:
            srv = q38sim.Server("meas", pol, k["al"], k["miss"], max_run=cap)
            st = {"n": 0, "B": 0, "maxB": 0}
            orig = srv.t_round
            def t_round(B, ctx, orig=orig, st=st):
                st["n"] += 1; st["B"] += B; st["maxB"] = max(st["maxB"], B)
                return orig(B, ctx)
            srv.t_round = t_round
            r = q38sim.simulate(tf["trees"], tf["measure"], c, f"c{c}-w300-d900", 900.0, srv, replay)
            r.pop("rows")
            r["avgB"] = st["B"] / max(1, st["n"]); r["maxB"] = st["maxB"]
            out[f"{pol}/c{c}/cap{cap}"] = r
            print(f"{pol} c={c} cap={cap:>7} tput={r['tput']:.0f} i50={r['i50']:.1f} i90={r['i90']:.1f} t50={r['t50']:.2f} t90={r['t90']:.2f} t99={r['t99']:.1f} "
                  f"avgB={r['avgB']:.1f} maxB={r['maxB']} busy={r['busy']}", flush=True)
json.dump(out, open(sys.argv[5], "w"), ensure_ascii=False, indent=1)
