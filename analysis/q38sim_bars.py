#!/usr/bin/env python3
"""算子层的堆叠条形图：prefill 每个新 token 的时间、decode 每轮的时间，各档（Roofline / 现有最快 kernel / 现在的 kernel / 端到端）按类别拆开。
用法：q38sim_bars.py <out.png>"""
import os, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q38sim as q

SURF, INK, INK2, GRID = "#ffffff", "#1f2328", "#59636e", "#e3e6ea"
COL = {"GEMM": "#257de0", "目标模型线性层": "#257de0", "attention": "#f47230", "小算子": "#00b894", "小算子和间隙": "#00b894",
       "GDN 状态": "#8e5bd9", "草稿模型": "#b08900", "lm_head": "#d6409f", "其余": "#8b96a3", "端到端多出来的": "#c9d0d8"}
W, H = 1400, 880


def bars(s, x0, y0, w, title, unit, rows, xmax, ticks, order, note):
    """rows: [(名字, 右侧说明, {类别: 值})]"""
    s.append(f'<text x="{x0}" y="{y0}" font-size="16" font-weight="600" fill="{INK}">{title}</text>')
    lab = 210
    px = lambda v: x0 + lab + v / xmax * (w - lab - 150)
    top = y0 + 26
    bh, gap = 34, 20
    bot = top + len(rows) * (bh + gap)
    for t in ticks:
        s.append(f'<line x1="{px(t):.1f}" y1="{top-6}" x2="{px(t):.1f}" y2="{bot}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{px(t):.1f}" y="{bot+16}" font-size="12" fill="{INK2}" text-anchor="middle">{t}</text>')
    s.append(f'<text x="{px(xmax/2):.1f}" y="{bot+36}" font-size="12" fill="{INK2}" text-anchor="middle">{unit}</text>')
    for i, (name, right, d) in enumerate(rows):
        y = top + i * (bh + gap)
        s.append(f'<text x="{x0+lab-10}" y="{y+bh/2+5}" font-size="13" fill="{INK}" text-anchor="end">{name}</text>')
        acc = 0.0
        for k in order:
            v = d.get(k, 0.0)
            if v <= 0:
                continue
            xa, xb = px(acc), px(acc + v)
            s.append(f'<rect x="{xa+1:.1f}" y="{y}" width="{max(0.5, xb-xa-2):.1f}" height="{bh}" rx="3" fill="{COL[k]}"/>')
            if xb - xa > 34:
                ink = INK if k == "端到端多出来的" else "#ffffff"
                s.append(f'<text x="{(xa+xb)/2:.1f}" y="{y+bh/2+4.5}" font-size="12" fill="{ink}" text-anchor="middle">{v:.1f}</text>')
            acc += v
        s.append(f'<text x="{px(acc)+8:.1f}" y="{y+bh/2+5}" font-size="13" font-weight="600" fill="{INK}">{right}</text>')
    s.append(f'<text x="{x0}" y="{bot+60}" font-size="12" fill="{INK2}">{note}</text>')
    return bot + 60


def main():
    out = sys.argv[1]
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Noto Sans CJK SC, Noto Sans, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
         f'<text x="40" y="44" font-size="22" font-weight="600" fill="{INK}">Qwen3.8-27B · 1×H100 · 一次前向的时间按算子拆开：Roofline 对现在</text>',
         f'<text x="40" y="72" font-size="14" fill="{INK2}">每类算子单独算时间再相加。Roofline = max(FLOP ÷ 峰值算力, 读写字节 ÷ 显存带宽)，算子之间没有开销。条越短越好。</text>']
    # 图例
    x = 40
    for k in ("GEMM", "attention", "小算子", "GDN 状态", "草稿模型", "lm_head", "其余", "端到端多出来的"):
        name = {"GEMM": "FP8 线性层（GEMM / 读权重）", "小算子": "norm / 量化 / 激活 / GDN 递推 / 间隙", "GDN 状态": "GDN 状态读写（decode）",
                "草稿模型": "DFlash2 草稿模型", "其余": "其余小 GEMM、拷贝", "端到端多出来的": "端到端比 kernel 相加多出的 8.5%"}.get(k, k)
        s.append(f'<rect x="{x}" y="92" width="14" height="14" rx="3" fill="{COL[k]}"/>')
        s.append(f'<text x="{x+20}" y="104" font-size="12.5" fill="{INK}">{name}</text>')
        x += 30 + 12.4 * sum(1 if ord(c) > 255 else 0.56 for c in name)
    # prefill：每个新 token 的 µs（上下文位置 15K = 这份负载里冷 token 的平均位置）
    rows = []
    for prof, name in (("roof", "Roofline（数据手册峰值）"), ("roof_clk", "Roofline（持续频率 78%）"),
                       ("best", "每类换成现有最快 kernel"), ("cur", "现在的 kernel（x6）")):
        d = {k: v * 1e6 for k, v in q.prefill_tok_time(prof, 15000).items()}
        rows.append((name, f"{1e6/sum(d.values())/1000:.1f}K tok/s", d))
    d = dict(rows[-1][2])
    d["端到端多出来的"] = sum(d.values()) * (q.E2E_RESID - 1)
    rows.append(("端到端实测（时间账）", f"{1e6/sum(d.values())/1000:.1f}K tok/s", d))
    y = bars(s, 40, 150, 1320, "Prefill：每算一个新 token 的时间（µs）", "µs / token（上下文位置 15K，chunk 8192）", rows, 70, [0, 10, 20, 30, 40, 50, 60, 70],
             ("GEMM", "attention", "小算子", "其余", "端到端多出来的"),
             "GEMM：48.7 GFLOP / token，DeepGEMM 到 FP8 稠密峰值的 64%–67%，cuBLASLt 69%–72%。attention：trtllm fmha_v2 到峰值的 47%。小算子的 Roofline 按读写字节算（GDN 递推那一项偏乐观）。")
    # decode：每轮 ms，B=1 和 B=8
    rows = []
    for B in (1, 8):
        for prof, name in (("roof", "Roofline"), ("cur", "现在的 kernel（x6）")):
            d = {k: v * 1e3 for k, v in q.decode_round_time(prof, B, B * 16000).items()}
            if prof == "cur":
                d["端到端多出来的"] = sum(d.values()) * (q.E2E_RESID - 1)
            rows.append((f"{name}，{B} 路", f"{sum(d.values()):.1f} ms", d))
    bars(s, 40, y + 40, 1320, "Decode：一轮（草稿出 8 个 token + 一次 verify，平均接受约 4.1 个）的时间（ms）", "ms / 轮（每路上下文 16K）", rows, 24, [0, 4, 8, 12, 16, 20, 24],
         ("目标模型线性层", "草稿模型", "lm_head", "attention", "GDN 状态", "小算子和间隙", "端到端多出来的"),
         "线性层：每轮把 24.3 GB 的 FP8 权重读一遍，上限 7.3 ms，现在 9.0 ms（kernel 时长合计 9.8 ms，带宽上限 3.35 TB/s 的 74%–81%）。attention 和 GDN 状态随路数增长；小算子和间隙是 kernel 启动、norm、量化、采样。")
    s.append("</svg>")
    html = f'<!doctype html><html><head><meta charset="utf-8"><style>html,body{{margin:0;background:{SURF}}}svg{{display:block}}</style></head><body>{"".join(s)}</body></html>'
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, dir=os.path.dirname(os.path.abspath(out))) as f:
        f.write(html); hp = f.name
    try:
        subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        f"--window-size={W},{H}", f"--screenshot={os.path.abspath(out)}", "file://" + hp], check=True, capture_output=True, timeout=120)
    finally:
        os.unlink(hp)
    print("wrote", out)


main()
