#!/usr/bin/env python3
"""调度循环的时间账：从 scripts/acct_extract.sh 的输出（每个 run 一行的 metrics_post 计数）算每档 GPU 时间花在哪。
  wtE_acct.py <acct.txt> [arm 前缀,arm 前缀...]   # 同一族配置（服务端相同、只差主机层 / 档位）放一起拟合
模型：前向时间（run_batch + process_batch_result）= 冷 prefill token / P + decode 轮数 × a + 每轮里的请求数之和 × b，最小二乘拟合 P、a、b。
族名前加 op:（例如 op:x6,o8-x5-hicr5）时不拟合，P、a、b 取算子模型（analysis/q38sim.py：kernel 实测逐个相加 × 端到端系数）。
冷 token 数和 decode 的批大小都随负载一起涨，拟合分不开 prefill 和 decode（b 会拟合成 0）；x5 / x6 / x7 这一族用 op:。
注意：计数是服务整个生命周期的累计（预热 5 分钟 + 计分 15 分钟 + 收尾），和客户端只算计分窗口的数不是同一个范围。"""
import re, sys


def lstsq3(A, y):
    """最小二乘（正规方程 + 高斯消元），不依赖 numpy。"""
    n = len(A[0])
    M = [[sum(r[i] * r[j] for r in A) for j in range(n)] + [sum(r[i] * v for r, v in zip(A, y))] for i in range(n)]
    for i in range(n):
        piv = max(range(i, n), key=lambda k: abs(M[k][i])); M[i], M[piv] = M[piv], M[i]
        for k in range(n):
            if k != i:
                f = M[k][i] / M[i][i]
                M[k] = [a - f * b for a, b in zip(M[k], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]

def op_coef():
    """算子模型的系数 [每个冷 token 的秒数, 每轮 decode 的固定秒数, 每路每轮的秒数]。只适用于 x5 / x6 / x7 的服务端配置。"""
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import q38sim as q
    pf = sum(q.prefill_tok_time("cur", 15000).values()) * q.E2E_RESID
    r1 = sum(q.decode_round_time("cur", 1, 16000).values()) * q.E2E_RESID
    r8 = sum(q.decode_round_time("cur", 8, 8 * 16000).values()) * q.E2E_RESID
    b = (r8 - r1) / 7
    return [pf, r1 - b, b]


rows = []
for line in open(sys.argv[1]):
    p = line.split()
    m = re.match(r"(\w+)/(.+)-c(\d+)$", p[0])
    d = {k: float(v) for k, v in (x.split("=") for x in p[1:])}
    d.setdefault("verify", d.get("pass_decode_cuda_graph", 0.0))   # 不带 MTP 的 arm 没有 verify 计数
    d.update(rnd=m.group(1), arm=m.group(2), c=int(m.group(3)))
    d["wall"] = sum(v for k, v in d.items() if k.startswith("st_"))
    d["busy"] = d["st_run_batch"] + d["st_process_batch_result"]
    rows.append(d)
fams = sys.argv[2].split(",") if len(sys.argv) > 2 else ["o5-x5,o7-x5-hicr4,o8-x5-hicr5", "wt-s1best"]
for fam in sys.argv[2:] or fams:
    op = fam.startswith("op:")
    fam = fam[3:] if op else fam
    arms = fam.split(",")
    rs = sorted((r for r in rows if r["arm"] in arms), key=lambda r: (r["c"], r["arm"], r["rnd"]))
    if len(rs) < 3:
        continue
    A = [[r["tok_input"], r["pass_decode_cuda_graph"], r["verify"]] for r in rs]
    y = [r["busy"] for r in rs]
    if op:
        x = op_coef()
    else:
        try:
            x = lstsq3(A, y)
        except ZeroDivisionError:   # 不带 MTP：verify 计数就是 decode 轮数，两列一样
            x = [0.0, 0.0, -1.0]
        if x[2] < 0:   # 批内请求数那一项拟合成负的：数据分不开这两项，去掉它重拟
            x = lstsq3([r[:2] for r in A], y) + [0.0]
    P, a, b = 1 / x[0], x[1] * 1e3, x[2] * 1e3
    res = [sum(c * v for c, v in zip(r, x)) - t for r, t in zip(A, y)]
    print(f"== {fam}：{'算子模型' if op else '拟合'} prefill {P:,.0f} tok/s；decode 每轮 {a:.1f} ms + {b:.2f} ms × 批内请求数；残差 RMS {(sum(e * e for e in res) / len(res)) ** 0.5:.0f} s（{len(rs)} 个 run）")
    print("  run | 累计墙钟 s | prefill / decode / 空闲 / HiCache 拷贝 / 其余（占比 %）| 冷 token M | prefill 次数 | decode 轮数 | 平均批 | 每轮 ms | 每秒轮数")
    scs = []
    for r in rs:
        pf = r["tok_input"] * x[0]; dc = r["pass_decode_cuda_graph"] * x[1] + r["verify"] * x[2]
        sc = r["busy"] / (pf + dc)   # 按这个 run 的实测前向时间归一
        scs.append(sc)
        pf, dc = pf * sc, dc * sc
        hc = r.get("backup_s", 0) + r.get("load_s", 0)
        idle = r["st_idle"]; oth = r["wall"] - r["busy"] - idle
        B = r["verify"] / r["pass_decode_cuda_graph"]
        w = r["wall"]
        print(f"  {r['rnd']}/{r['arm']}-c{r['c']:<3} | {w:6.0f} | {100*pf/w:4.1f} / {100*dc/w:4.1f} / {100*idle/w:4.1f} / {100*hc/w:3.1f} / {100*(oth)/w:4.1f} | {r['tok_input']/1e6:5.2f} | {r['pass_prefill_cuda_graph']:5.0f} | {r['pass_decode_cuda_graph']:6.0f} | {B:4.1f} | {1e3*dc/r['pass_decode_cuda_graph']:4.1f} | {r['pass_decode_cuda_graph']/w:4.1f}")
    print(f"  模型算出的前向时间 ÷ 实测：{1/max(scs):.3f}–{1/min(scs):.3f}（逐 run；占比已按实测前向时间归一）")
